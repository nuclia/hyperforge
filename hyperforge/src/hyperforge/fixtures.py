import asyncio
import logging
import os
import socket
from unittest.mock import patch

import nucliadb_sdk
import pytest
import requests
from cryptography.fernet import Fernet
from nucliadb_sdk import NucliaDBAsync
from nucliadb_sdk.tests.fixtures import NucliaFixture
from pytest_docker_fixtures import images
from pytest_docker_fixtures.containers.valkey import valkey_image
from redis.asyncio import Redis

from hyperforge.api.settings import Settings
from hyperforge.minimal_fixtures import (  # noqa: F401
    cassette_nua_key,
    suppress_test_noise,
    vcr_config,
)
from hyperforge.server.cache import ValkeyCache
from hyperforge.utils.http import SafeTransport

# Keep the test NucliaDB self-contained. This applies when recording and
# replaying cassettes so local search results do not depend on an external NUA.
images.settings["nucliadb"]["env"]["dummy_predict"] = "True"  # type: ignore

NUCLIA_Make_article = "https://storage.googleapis.com/ncl-testbed-gcp-stage-1/test_nucliadb/articles.export"


def free_port() -> int:
    sock = socket.socket()
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


async def init_fixture(
    nucliadb: NucliaFixture,
    dataset_slug: str,
    dataset_location: str,
    semantic_model: str = "en-2024-04-24",
    generative_model: str = "chatgpt-azure-4o",
    kbid: str | None = None,
):
    sdk = nucliadb_sdk.NucliaDB(region="on-prem", url=nucliadb.url)
    slug = dataset_slug
    learning_configuration = {
        "semantic_model": semantic_model,
        "semantic_models": [semantic_model],
        "semantic_vector_similarity": "dot",
        "semantic_vector_size": 768,
        "semantic_threshold": 0.47,
        "semantic_matryoshka_dims": [],
        "semantic_model_configs": {
            semantic_model: {
                "similarity": 0,
                "size": 768,
                "threshold": 0.47,
                "max_tokens": 2048,
                "matryoshka_dims": [],
            }
        },
        "generative_model": generative_model,
    }

    kb_obj = sdk.create_knowledge_box(
        uuid=kbid, slug=slug, learning_configuration=learning_configuration
    )
    kbid = kb_obj.uuid

    import_resp = requests.get(dataset_location)  # noqa: ASYNC210
    assert import_resp.status_code == 200, (
        f"Error pulling dataset {dataset_location}:{import_resp.status_code}"
    )
    import_data = import_resp.content

    import_id = sdk.start_import(kbid=kbid, content=import_data).import_id
    assert sdk.import_status(kbid=kbid, import_id=import_id).status.value == "finished"

    return kbid


@pytest.fixture(scope="session")
def article_dataset(nucliadb: NucliaFixture):
    kbid = asyncio.run(
        init_fixture(
            nucliadb,
            "conv",
            NUCLIA_Make_article,
            "multilingual-2024-05-06",
            "chatgpt-4.1",
            kbid="00000000-0000-0000-0000-000000000001",
        )
    )
    yield kbid


@pytest.fixture
async def arag_settings(sdk_async: NucliaDBAsync, valkey_url: str):
    yield Settings(
        running_environment="test",
        valkey_url=valkey_url,
        valkey_cluster_mode=False,
        memory_reader_nucliadb=sdk_async.base_url,
        memory_writer_nucliadb=sdk_async.base_url,
        memory_search_nucliadb=sdk_async.base_url,
        dummy_idp=True,
    )


@pytest.fixture(scope="session")
async def valkey():
    host, port = valkey_image.run()
    yield host, port
    valkey_image.stop()


@pytest.fixture
async def valkey_cache(valkey):
    yield ValkeyCache(Redis(host=valkey[0], port=valkey[1], decode_responses=True))


@pytest.fixture
async def valkey_url(valkey):
    yield f"redis://{valkey[0]}:{valkey[1]}"


@pytest.fixture(autouse=True, scope="session")
def setup_encryption_key():
    os.environ["ENCRYPTION_SECRET_KEY"] = Fernet.generate_key().decode()
    yield


@pytest.fixture
async def disable_safe_transport():
    with patch.object(SafeTransport, "is_private_address", return_value=False):
        yield


class _VCRTaskExceptionFilter(logging.Filter):
    """Suppress 'Task exception was never retrieved' asyncio errors from vcrpy."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            record.levelno == logging.ERROR
            and "Task exception was never retrieved" in record.getMessage()
            and "_record_responses" in record.getMessage()
        )


@pytest.fixture
def load_agents():
    from hyperforge.configure import (
        load_all_configurations,
        load_entry_point_plugins,
        scan,
    )

    load_entry_point_plugins()
    for module in [
        "hyperforge_external",
        "hyperforge_nucliadb",
        "hyperforge_mcp",
        "hyperforge_a2a",
        "hyperforge_http",
        "hyperforge_google",
        "hyperforge_perplexity",
    ]:
        scan(module)
        load_all_configurations(module)
