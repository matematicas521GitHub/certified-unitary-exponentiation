PY := python3

.PHONY: all paper verify verify-fast benchmark figures clean clean-tex

all: verify-fast paper figures

paper:
	tectonic -X compile paper/main.tex --outdir paper || \
	( cd paper && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex )

verify:
	$(PY) code/verify_math.py
	$(PY) code/verify_pade_bound.py
	$(PY) code/experiments_fixed.py
	$(PY) code/verify_integration.py

verify-fast:
	$(PY) code/verify_math.py
	$(PY) code/verify_pade_bound.py

benchmark:
	$(PY) code/benchmark_reproducible.py

figures:
	$(PY) figures/make_figures.py

clean:
	rm -rf outputs_benchmark code/outputs_benchmark outputs_verification
	mkdir -p outputs_verification && touch outputs_verification/.gitkeep

clean-tex:
	rm -f paper/*.aux paper/*.log paper/*.out paper/*.toc paper/*.fdb_latexmk paper/*.fls paper/*.synctex.gz
