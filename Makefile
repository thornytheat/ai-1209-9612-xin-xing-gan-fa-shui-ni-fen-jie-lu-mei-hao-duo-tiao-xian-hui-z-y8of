PYTHONPATH ?= src
PYTHON ?= python3

.PHONY: test demo bench fault-replay serve clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m calciner_coal_scale.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m calciner_coal_scale.cli bench --items 500

fault-replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m calciner_coal_scale.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m calciner_coal_scale.cli serve --host 0.0.0.0 --port 8000

clean:
	find . -name "__pycache__" -type d -exec rm -rf {} +
	rm -f *.sqlite3 *.sqlite3-wal *.sqlite3-shm
