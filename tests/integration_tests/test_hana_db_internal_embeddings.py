"""Test HANA vectorstore's internal embedding functionality."""

import os
import re
import time
from typing import Any, Generator

import pytest
from hdbcli import dbapi

from langchain_hana import HanaDB, HanaInternalEmbeddings
from tests.integration_tests.hana_test_constants import HanaTestConstants
from tests.integration_tests.hana_test_utils import HanaTestUtils


class Config:
    def __init__(self) -> None:
        self.conn: dbapi.Connection
        self.schema_name: str = ""
        self.explicit_schema_name: str = ""
        self.embedding: HanaInternalEmbeddings


config = Config()

# The rate limit for remote-source VECTOR_EMBEDDING calls is model-dependent.
# Adjust this budget (calls per wall-clock minute) to match the limit of the
# model configured in CI, until the VECTOR_EMBEDDING function provides a
# configuration to do this internally.
_REMOTE_CALLS_PER_MINUTE_BUDGET = 80

_VE_CALL_RE = re.compile(r"VECTOR_EMBEDDING\s*\(([^)]*)\)", re.IGNORECASE)


def _count_remote_ve(sql: str) -> int:
    """Remote-source VECTOR_EMBEDDING calls in one statement (>= 4 args)."""
    return sum(1 for m in _VE_CALL_RE.finditer(sql) if m.group(1).count(",") >= 3)


class _RemoteCallBudget:
    """Blocks so remote VECTOR_EMBEDDING calls stay within the per-minute budget."""

    def __init__(self, budget: int) -> None:
        self._budget = budget
        self._minute = -1
        self._used = 0

    def consume(self, calls: int) -> None:
        if calls <= 0:
            return
        while True:
            now = time.time()
            minute = int(now // 60)
            if minute != self._minute:
                self._minute = minute
                self._used = 0
            if self._used == 0 and calls > self._budget:
                self._used = calls
                return
            if self._used + calls <= self._budget:
                self._used += calls
                return
            time.sleep(60 - (now % 60) + 0.05)  # wait for the minute to reset


# Global so the budget survives the per-combo reconnections (the quota is per
# account and resets on the wall-clock minute).
_remote_budget = _RemoteCallBudget(_REMOTE_CALLS_PER_MINUTE_BUDGET)


class _ThrottledCursor:
    """Cursor wrapper that charges remote VECTOR_EMBEDDING calls to the budget."""

    def __init__(self, cursor: Any) -> None:
        self._cursor = cursor
        # map_merge embeds one row per text via MAP_MERGE; the row count surfaces
        # only as the temp-table batch size, carried here until the MAP_MERGE.
        self._pending_rows = 0
        self._pending_remote = False

    def execute(self, operation: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(operation, str):
            upper = operation.upper()
            if "CREATE FUNCTION" in upper:
                self._pending_remote = _count_remote_ve(operation) > 0
            elif "MAP_MERGE" in upper:
                if self._pending_rows and self._pending_remote:
                    _remote_budget.consume(self._pending_rows)
                self._pending_rows = 0
                self._pending_remote = False
            else:
                _remote_budget.consume(_count_remote_ve(operation))
        return self._cursor.execute(operation, *args, **kwargs)

    def executemany(self, operation: Any, seq_of_params: Any, *a: Any, **k: Any) -> Any:
        if isinstance(operation, str):
            try:
                rows = len(seq_of_params)
            except TypeError:
                seq_of_params = list(seq_of_params)
                rows = len(seq_of_params)
            remote = _count_remote_ve(operation)
            if remote:
                _remote_budget.consume(remote * rows)
            elif rows:
                self._pending_rows = rows
        return self._cursor.executemany(operation, seq_of_params, *a, **k)

    # Protocol dunders must be on the class; __getattr__ is bypassed for them.
    def __enter__(self) -> "_ThrottledCursor":
        self._cursor.__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        return self._cursor.__exit__(*exc)

    def __iter__(self) -> Any:
        return iter(self._cursor)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)


class _ThrottledConnection:
    """Connection wrapper whose cursors enforce the remote-call budget."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def cursor(self, *args: Any, **kwargs: Any) -> _ThrottledCursor:
        return _ThrottledCursor(self._conn.cursor(*args, **kwargs))

    def __enter__(self) -> "_ThrottledConnection":
        self._conn.__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        return self._conn.__exit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def is_internal_embedding_available(
    connection: dbapi.Connection, embedding: HanaInternalEmbeddings
) -> bool:
    """
    Check if the internal embedding function is available in HANA DB.
    Returns:
        bool: True if available, False otherwise.
    """
    if embedding.model_id is None:
        return False
    sql_params = (embedding.model_id,)
    if not embedding.remote_source:
        sql_str = """VECTOR_EMBEDDING('test', 'QUERY', ?)"""
    else:
        sql_str = (
            f"""VECTOR_EMBEDDING('test', 'QUERY', ?, "{embedding.remote_source}")"""
        )
    try:
        cur = connection.cursor()
        # Test the VECTOR_EMBEDDING function by executing a simple query
        cur.execute(
            ("SELECT TO_NVARCHAR(" f"{sql_str})" "FROM sys.DUMMY;"),
            sql_params,
        )
        cur.fetchall()  # Ensure the query executes successfully
        return True
    except Exception as e:
        print(f"Error checking internal embedding availability: {e}")  # noqa: T201
        return False
    finally:
        cur.close()


@pytest.fixture(
    scope="module",
    params=[None, "memoryview", "list", "tuple"],
    ids=["default", "memoryview", "list", "tuple"],
)
def vectoroutputtype_param(request):  # type: ignore[no-untyped-def]
    """Parametrize vectoroutputtype values for testing."""
    return request.param


@pytest.fixture(
    params=[
        None,
        {"model_id": os.environ["HANA_DB_RERANK_MODEL_ID"]},
        {
            "model_id": os.environ["HANA_DB_RERANK_MODEL_ID"],
            "rank_fields": ["start", "ready"],
        },
    ],
    ids=["no_rerank", "with_rerank", "with_rerank_and_rank_fields"],
)
def rerank_config_param(request):  # type: ignore[no-untyped-def]
    """Parametrize rerank_config for similarity search tests."""
    return request.param


def build_rerank_config(
    base_config: dict[str, Any] | None,
    top_n: int,
    query: str | None = None,
) -> dict[str, Any] | None:
    """Build full rerank_config by adding top_n to base config."""
    if base_config is None:
        return None
    result = base_config.copy()
    result["top_n"] = top_n
    if query is not None:
        result["query"] = query
    return result


@pytest.fixture(
    params=[
        ({"query": 5}, "rerank_config must contain 'query' and it must be a string"),
        ({"top_n": "not_an_int"}, "rerank_config 'top_n' must be a positive integer"),
        ({"model_id": 5}, "rerank_config 'model_id' must be a non-empty string"),
        ({"model_id": ""}, "rerank_config 'model_id' must be a non-empty string"),
        (
            {"rank_fields": "not_a_list"},
            "rerank_config 'rank_fields' must be a list of strings",
        ),
        (
            {"rank_fields": [1, 2, 3]},
            "rerank_config 'rank_fields' must be a list of strings",
        ),
    ],
    ids=[
        "query_not_str",
        "top_n_not_int",
        "model_id_not_str",
        "model_id_empty_str",
        "rank_fields_not_list",
        "rank_fields_not_str",
    ],
)
def invalid_rerank_config_with_error_message(
    request: pytest.FixtureRequest,
) -> tuple[dict[str, Any], str]:
    return request.param


@pytest.fixture
def invalid_rerank_config_non_existent_model_id() -> dict[str, str]:
    return {"query": "test_query", "model_id": "non_existing_model"}


@pytest.fixture(
    params=[False, True],
    ids=["implicit_schema", "explicit_schema"],
)
def schema_name(request: pytest.FixtureRequest) -> str:
    if request.param:
        return config.explicit_schema_name
    return ""


@pytest.fixture(
    scope="module",
    params=[
        {
            "internal_embedding_model_id": os.environ["HANA_DB_EMBEDDING_MODEL_ID"],
        },
        {
            "internal_embedding_model_id": os.environ[
                "HANA_DB_EMBEDDING_REMOTE_MODEL_ID"
            ],
            "remote_source": os.environ["HANA_DB_EMBEDDING_REMOTE_SOURCE"],
        },
        {
            "internal_embedding_model_id": os.environ[
                "HANA_DB_EMBEDDING_REMOTE_MODEL_ID"
            ],
            "remote_source_schema": os.environ[
                "HANA_DB_EMBEDDING_REMOTE_SOURCE_SCHEMA"
            ],
            "remote_source": os.environ["HANA_DB_EMBEDDING_REMOTE_SOURCE"],
        },
    ],
    ids=[
        "without_remote_source",
        "with_remote_source",
        "with_remote_source_and_schema",
    ],
)
def embedding_param(request: pytest.FixtureRequest) -> dict[str, str]:
    """Parametrize embedding values for testing."""
    return request.param


@pytest.fixture(scope="module", autouse=True)
def setup_connection(
    vectoroutputtype_param: str | None, embedding_param: dict[str, str]
) -> Generator[None, None, None]:
    """Setup connection with specific vectoroutputtype parameter."""
    # Build connection parameters
    conn_params: dict[str, Any] = {
        "address": os.environ["HANA_DB_ADDRESS"],
        "port": int(os.environ["HANA_DB_PORT"]),
        "user": os.environ["HANA_DB_USER"],
        "password": os.environ["HANA_DB_PASSWORD"],
    }

    # Only add vectoroutputtype if it's not None (to test default behavior)
    if vectoroutputtype_param is not None:
        conn_params["vectoroutputtype"] = vectoroutputtype_param

    # Throttle remote VECTOR_EMBEDDING calls to stay under the rate limit.
    config.conn = _ThrottledConnection(dbapi.connect(**conn_params))  # type: ignore[assignment]
    config.embedding = HanaInternalEmbeddings(**embedding_param)

    if not is_internal_embedding_available(config.conn, config.embedding):
        pytest.fail(
            f"Internal embedding function is not available "
            f"or the model id {config.embedding.model_id} is wrong"
        )

    schema_prefix = "LANGCHAIN_INT_EMB_TEST"
    HanaTestUtils.drop_old_test_schemas(config.conn, schema_prefix)
    config.schema_name = HanaTestUtils.generate_schema_name(config.conn, schema_prefix)
    HanaTestUtils.create_and_set_schema(config.conn, config.schema_name)
    config.explicit_schema_name = HanaTestUtils.generate_schema_name(
        config.conn, schema_prefix
    )
    HanaTestUtils.execute_sql(
        config.conn, f'CREATE SCHEMA "{config.explicit_schema_name}"'
    )

    yield

    HanaTestUtils.drop_schema_if_exists(config.conn, config.explicit_schema_name)
    HanaTestUtils.drop_schema_if_exists(config.conn, config.schema_name)
    config.conn.close()


@pytest.fixture(params=["REAL_VECTOR", "HALF_VECTOR"])
def vectorDB(
    request: pytest.FixtureRequest, schema_name: str
) -> Generator[HanaDB, None, None]:
    vectorDB = HanaDB(
        connection=config.conn,
        embedding=config.embedding,
        table_name=HanaTestConstants.TABLE_NAME,
        vector_column_type=request.param,
        schema_name=schema_name,
    )

    yield vectorDB

    if schema_name:
        HanaTestUtils.execute_sql(
            config.conn,
            f'DROP TABLE "{schema_name}"."{HanaTestConstants.TABLE_NAME}"',
        )
    else:
        HanaTestUtils.drop_table(config.conn, HanaTestConstants.TABLE_NAME)


@pytest.fixture
def table_name_with_cleanup(schema_name: str) -> Generator[str, None, None]:
    yield HanaTestConstants.TABLE_NAME_CUSTOM_DB
    if schema_name:
        HanaTestUtils.execute_sql(
            config.conn,
            f'DROP TABLE "{schema_name}"."{HanaTestConstants.TABLE_NAME_CUSTOM_DB}"',
        )
    else:
        HanaTestUtils.drop_table(config.conn, HanaTestConstants.TABLE_NAME_CUSTOM_DB)


@pytest.mark.parametrize("use_map_merge", [False, True])
def test_hanavector_add_texts(vectorDB: HanaDB, use_map_merge: bool) -> None:
    vectorDB.add_texts(
        texts=HanaTestConstants.TEXTS,
        metadatas=HanaTestConstants.METADATAS,
        use_map_merge=use_map_merge,
    )

    # check that embeddings have been created in the table
    number_of_texts = len(HanaTestConstants.TEXTS)
    number_of_rows = -1
    sql_str = f"SELECT COUNT(*) FROM {vectorDB._table_ref}"
    cur = config.conn.cursor()
    cur.execute(sql_str)
    if cur.has_result_set():
        rows = cur.fetchall()
        number_of_rows = rows[0][0]
    assert number_of_rows == number_of_texts


def test_hanavector_add_texts_map_merge_preserves_order(vectorDB: HanaDB) -> None:
    vectorDB.add_texts(
        texts=HanaTestConstants.TEXTS,
        metadatas=HanaTestConstants.METADATAS,
        use_map_merge=True,
    )

    # VECTOR_EMEDDING Function is at times non-deterministic
    # Therefore we use an approximate approach to assert the insertion order
    # is preserved
    for text, metadata in zip(HanaTestConstants.TEXTS, HanaTestConstants.METADATAS):
        result = vectorDB.similarity_search(query=text, k=1)
        assert len(result) == 1
        assert result[0].page_content == text
        assert result[0].metadata == metadata


@pytest.mark.parametrize("use_map_merge", [False, True])
def test_hanavector_from_texts(
    table_name_with_cleanup: str, schema_name: str, use_map_merge: bool
) -> None:
    table_name = table_name_with_cleanup
    vectorDB = HanaDB.from_texts(
        connection=config.conn,
        texts=HanaTestConstants.TEXTS,
        embedding=config.embedding,
        table_name=table_name,
        schema_name=schema_name,
        use_map_merge=use_map_merge,
    )

    # test if vectorDB is instance of HanaDB
    assert isinstance(vectorDB, HanaDB)

    # check that embeddings have been created in the table
    number_of_texts = len(HanaTestConstants.TEXTS)
    number_of_rows = -1
    sql_str = f"SELECT COUNT(*) FROM {vectorDB._table_ref}"
    cur = config.conn.cursor()
    cur.execute(sql_str)
    if cur.has_result_set():
        rows = cur.fetchall()
        number_of_rows = rows[0][0]
    assert number_of_rows == number_of_texts


def test_hanavector_similarity_search_with_metadata_filter(
    vectorDB: HanaDB, rerank_config_param: dict[str, Any] | None
) -> None:
    vectorDB.add_texts(
        texts=HanaTestConstants.TEXTS, metadatas=HanaTestConstants.METADATAS
    )
    rerank_config = build_rerank_config(rerank_config_param, top_n=3)

    search_result = vectorDB.similarity_search(
        HanaTestConstants.TEXTS[0],
        3,
        filter={"start": 100},
        rerank_config=rerank_config,
    )

    assert len(search_result) == 1
    assert HanaTestConstants.TEXTS[1] == search_result[0].page_content
    assert HanaTestConstants.METADATAS[1]["start"] == search_result[0].metadata["start"]
    assert HanaTestConstants.METADATAS[1]["end"] == search_result[0].metadata["end"]

    search_result = vectorDB.similarity_search(
        HanaTestConstants.TEXTS[0],
        3,
        filter={"start": 100, "end": 150},
        rerank_config=rerank_config,
    )
    assert len(search_result) == 0

    search_result = vectorDB.similarity_search(
        HanaTestConstants.TEXTS[0],
        3,
        filter={"start": 100, "end": 200},
        rerank_config=rerank_config,
    )
    assert len(search_result) == 1
    assert HanaTestConstants.TEXTS[1] == search_result[0].page_content
    assert HanaTestConstants.METADATAS[1]["start"] == search_result[0].metadata["start"]
    assert HanaTestConstants.METADATAS[1]["end"] == search_result[0].metadata["end"]


def test_hanavector_similarity_search_with_metadata_filter_invalid_rerank_config(
    vectorDB: HanaDB,
    invalid_rerank_config_with_error_message: tuple[dict[str, Any], str],
) -> None:
    invalid_rerank_config, expected_error_message = (
        invalid_rerank_config_with_error_message
    )

    vectorDB.add_texts(
        texts=HanaTestConstants.TEXTS, metadatas=HanaTestConstants.METADATAS
    )

    with pytest.raises(ValueError, match=expected_error_message):
        vectorDB.similarity_search(
            HanaTestConstants.TEXTS[0],
            3,
            filter={"start": 100},
            rerank_config=invalid_rerank_config,
        )


def test_hanavector_similarity_search_with_metadata_filter_invalid_rerank_model_id(
    vectorDB: HanaDB, invalid_rerank_config_non_existent_model_id: dict[str, str]
) -> None:
    with pytest.raises(dbapi.Error):
        vectorDB.similarity_search(
            HanaTestConstants.TEXTS[0],
            1,
            filter={"start": 100},
            rerank_config=invalid_rerank_config_non_existent_model_id,
        )


def test_hanavector_similarity_search_simple(
    vectorDB: HanaDB, rerank_config_param: dict[str, Any] | None
) -> None:
    vectorDB.add_texts(texts=HanaTestConstants.TEXTS)
    rerank_config = build_rerank_config(rerank_config_param, top_n=1)

    assert (
        HanaTestConstants.TEXTS[0]
        == vectorDB.similarity_search(
            HanaTestConstants.TEXTS[0], 1, rerank_config=rerank_config
        )[0].page_content
    )
    assert (
        HanaTestConstants.TEXTS[1]
        != vectorDB.similarity_search(
            HanaTestConstants.TEXTS[0], 1, rerank_config=rerank_config
        )[0].page_content
    )


@pytest.mark.parametrize("k", [0, -4])
def test_hanavector_similarity_search_simple_invalid(vectorDB: HanaDB, k: int) -> None:
    with pytest.raises(ValueError, match="must be an integer greater than 0"):
        vectorDB.similarity_search(HanaTestConstants.TEXTS[0], k)


def test_hanavector_similarity_search_simple_invalid_rerank_config(
    vectorDB: HanaDB,
    invalid_rerank_config_with_error_message: tuple[dict[str, Any], str],
) -> None:
    invalid_rerank_config, expected_error_message = (
        invalid_rerank_config_with_error_message
    )

    vectorDB.add_texts(texts=HanaTestConstants.TEXTS)

    with pytest.raises(ValueError, match=expected_error_message):
        vectorDB.similarity_search(
            HanaTestConstants.TEXTS[0], 1, rerank_config=invalid_rerank_config
        )


def test_hanavector_similarity_search_simple_invalid_rerank_model_id(
    vectorDB: HanaDB, invalid_rerank_config_non_existent_model_id: dict[str, str]
) -> None:
    with pytest.raises(dbapi.Error):
        vectorDB.similarity_search(
            HanaTestConstants.TEXTS[0],
            1,
            rerank_config=invalid_rerank_config_non_existent_model_id,
        )


def test_hanavector_max_marginal_relevance_search(vectorDB: HanaDB) -> None:
    vectorDB.add_texts(texts=HanaTestConstants.TEXTS)

    search_result = vectorDB.max_marginal_relevance_search(
        HanaTestConstants.TEXTS[0], k=2, fetch_k=20
    )

    assert len(search_result) == 2
    assert search_result[0].page_content == HanaTestConstants.TEXTS[0]
    assert search_result[1].page_content != HanaTestConstants.TEXTS[0]


@pytest.mark.parametrize(
    "k, fetch_k, error_msg",
    [
        (0, 20, "must be an integer greater than 0"),
        (-4, 20, "must be an integer greater than 0"),
        (2, 0, "greater than or equal to 'k'"),
    ],
)
def test_hanavector_max_marginal_relevance_search_invalid(
    vectorDB: HanaDB, k: int, fetch_k: int, error_msg: str
) -> None:
    with pytest.raises(ValueError, match=error_msg):
        vectorDB.max_marginal_relevance_search(HanaTestConstants.TEXTS[0], k, fetch_k)


@pytest.mark.parametrize(
    "k, fetch_k, error_msg",
    [
        (0, 20, "must be an integer greater than 0"),
        (-4, 20, "must be an integer greater than 0"),
        (2, 0, "greater than or equal to 'k'"),
    ],
)
async def test_hanavector_max_marginal_relevance_search_async_invalid(
    vectorDB: HanaDB, k: int, fetch_k: int, error_msg: str
) -> None:
    with pytest.raises(ValueError, match=error_msg):
        await vectorDB.amax_marginal_relevance_search(
            HanaTestConstants.TEXTS[0], k, fetch_k
        )
