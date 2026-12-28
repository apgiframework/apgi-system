.PHONY: help install lock policy run gui gui-main gui-simulation gui-assistant gui-states gui-tests gui-utils assistant test protocols-check test-unit test-property test-integration test-coverage coverage-report coverage-gaps clean format lint

help:
	@echo "APGI System - Available Commands"
	@echo ""
	@echo "Installation & Setup:"
	@echo "  make install           - Install dependencies (pinned by requirements.lock)"
	@echo "  make lock              - Regenerate requirements.lock"
	@echo ""
	@echo "Applications:"
	@echo "  make run               - FastAPI server on port 8000"
	@echo "  make assistant         - AI Assistant CLI"
	@echo ""
	@echo "GUI Applications:"
	@echo "  make gui               - Main APGI GUI"
	@echo "  make gui-main          - APGI Application GUI"
	@echo "  make gui-simulation    - APGI Simulation GUI"
	@echo "  make gui-assistant     - Assistant GUI"
	@echo "  make gui-states        - Psychological States GUI"
	@echo "  make gui-tests         - Tests GUI"
	@echo "  make gui-utils         - Utilities GUI"
	@echo ""
	@echo "Development:"
	@echo "  make format            - Black + isort formatting"
	@echo "  make lint              - Flake8 + mypy checks"
	@echo "  make clean             - Remove cache and temp files"
	@echo ""
	@echo "Testing:"
	@echo "  make test              - Run all tests"
	@echo "  make test-unit         - Unit tests only"
	@echo "  make test-integration  - Integration tests only"
	@echo "  make test-coverage     - Tests with coverage"
	@echo "  make coverage-report   - HTML coverage report"
	@echo ""
	@echo "Validation:"
	@echo "  make protocols-check   - Validate protocols"
	@echo "  make policy            - Run repo-policy checks"

install:
	pip install -r requirements.txt -c requirements.lock

lock:
	@uv --version | grep -q "0.14.0" || echo "note: CI compares the lock with uv 0.14.0"
	uv pip compile requirements.txt --universal --python-version 3.11 -o requirements.lock

policy:
	python scripts/sync_identifiers.py --check
	python scripts/check_readme_status.py
	python scripts/check_forbidden_language.py
	python scripts/check_model_registry.py
	python scripts/check_import_cycles.py

run:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# GUI Applications
gui:
	python3 APGI_GUI.py

gui-main:
	python3 APGI_Application_GUI.py

gui-simulation:
	python3 APGI_Simulation_GUI.py

gui-assistant:
	python3 Assistant_GUI.py

gui-states:
	python3 Psychological_States_GUI.py

gui-tests:
	python3 Tests_GUI.py

gui-utils:
	python3 Utils_GUI.py

# CLI Applications
assistant:
	python3 AI_Assistant.py

protocols-check:
	python3 scripts/validate_protocols.py

test:
	pytest tests/ -v

test-unit:
	pytest tests/unit/ -v -m unit

test-property:
	pytest tests/property/ -v -m property

test-integration:
	pytest tests/integration/ -v -m integration

test-coverage:
	python3 benchmarks/run_coverage.py

coverage-report:
	pytest tests/ -v --cov=apgi_framework --cov=api --cov-report=html --cov-report=term-missing
	@echo "\nHTML report: htmlcov/index.html"

coverage-gaps:
	python3 utils/analyze_gaps.py

clean:
	python3 delete_pycache.py --yes
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -type f -name ".coverage" -delete
	find . -type f -name "coverage.json" -delete
	find . -type f -name "coverage.xml" -delete
	find . -type f -name "coverage_gap_analysis.json" -delete

format:
	black apgi_framework/ api/ tests/
	isort apgi_framework/ api/ tests/

lint:
	flake8 apgi_framework/ api/ tests/
	mypy apgi_framework/ api/ --ignore-missing-imports
