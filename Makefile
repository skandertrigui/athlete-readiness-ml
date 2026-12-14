.PHONY: install pipeline notebook test

install:
	pip install -r requirements.txt

pipeline:
	python -m src.run_pipeline

notebook:
	jupytext --to ipynb notebooks/analysis.py
	jupyter nbconvert --to notebook --execute notebooks/analysis.ipynb --inplace

test:
	pytest -q