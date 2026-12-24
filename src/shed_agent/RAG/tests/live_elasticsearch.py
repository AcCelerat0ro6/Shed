"""显式配置的 ES 联调环境。每个用例只写入自己生成的临时索引。"""

import os
from uuid import uuid4

import pytest

from shed_agent.RAG import ElasticsearchSettings


def live_elasticsearch_settings() -> ElasticsearchSettings:
    addr = os.getenv("RAG_TEST_ELASTICSEARCH_ADDR")
    if not addr:
        pytest.skip("set RAG_TEST_ELASTICSEARCH_ADDR to run Elasticsearch 8 integration tests")
    return ElasticsearchSettings(
        addr=addr,
        username=os.getenv("RAG_TEST_ELASTICSEARCH_USERNAME", ""),
        password=os.getenv("RAG_TEST_ELASTICSEARCH_PASSWORD", ""),
        index="rag_test_" + uuid4().hex,
    )
