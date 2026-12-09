REPO_ROOT := ..
include ../hyperforge.mk

.PHONY: test-cov
test-cov:
	uv run $(PYTEST) $(pytest_cov_report_flags) --cov=hyperforge --cov-config=../../.coveragerc tests/


build-ui:
	cd frontend && npm run build
	rm -rf src/hyperforge/static
	cp -r frontend/dist src/hyperforge/static

dev-ui:
	cd frontend && npm install && npm run dev
