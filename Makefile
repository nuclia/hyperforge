COMPONENTS := \
	hyperforge \
	toolkits/external \
	toolkits/google \
	toolkits/http \
	toolkits/mcp \
	toolkits/a2a \
	toolkits/nucliadb \
	toolkits/perplexity

install:
	uv sync

install-test:
	uv sync --group dev

format fmt:
	@for dir in $(COMPONENTS); do $(MAKE) -C $$dir format || exit 1; done

extract-openai:
	uv run arag-extract-openapi  $(DOCS_FILE) $(API_VERSION) $(HASH)

lint:
	@for dir in $(COMPONENTS); do $(MAKE) -C $$dir lint || exit 1; done

dockers:
	docker build -t arag . -f HYPERFORGE.Dockerfile

all-tests:
	@for dir in $(COMPONENTS); do $(MAKE) -C $$dir test || exit 1; done

license-check:
	docker run -it --rm -v $(shell pwd):/github/workspace ghcr.io/apache/skywalking-eyes/license-eye header check

license-fix:
	docker run -it --rm -v $(shell pwd):/github/workspace ghcr.io/apache/skywalking-eyes/license-eye header fix

OPENAI_BASE_URL ?= http://localhost:1234/v1

test-local:
	OPENAI_BASE_URL="$(OPENAI_BASE_URL)" \
	OPENAI_MODEL="thinkingmachines/inkling-2-mini" \
	uv run python example_local_openai_harness.py
