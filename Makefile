.PHONY: install toy train-toy eval-toy serve test
install:
	pip install -r requirements.txt
toy:
	python scripts/make_toy_data.py --out data
train-toy: toy
	python -m robustdetect.cli train-image --data data/image/toyA --out checkpoints/toyA_adv.pt --adv pgd --epochs 3
	python -m robustdetect.cli train-image --data data/image/toyA --out checkpoints/toyA_std.pt --adv none --epochs 3
	python -m robustdetect.cli train-image --data data/image/toyB --out checkpoints/toyB_adv.pt --adv pgd --epochs 3
	python -m robustdetect.cli train-text --data data/text/toyA --out checkpoints/toyA_text_adv --adv pgd --epochs 2
	python -m robustdetect.cli train-text --data data/text/toyB --out checkpoints/toyB_text_adv --adv pgd --epochs 2
	cp checkpoints/toyA_adv.pt checkpoints/image.pt
	rm -rf checkpoints/text && cp -r checkpoints/toyA_text_adv checkpoints/text
eval-toy:
	python -m robustdetect.cli eval-image --ckpt checkpoints/toyA_adv.pt --data data/image/toyA --name image_adv
	python -m robustdetect.cli eval-image --ckpt checkpoints/toyA_std.pt --data data/image/toyA --name image_standard
	python -m robustdetect.cli cross-eval --modality image --runs toyA=checkpoints/toyA_adv.pt toyB=checkpoints/toyB_adv.pt --tests toyA=data/image/toyA toyB=data/image/toyB --out results/cross_dataset_image.json
	python -m robustdetect.cli eval-text --ckpt checkpoints/toyA_text_adv --csv data/text/toyA/test.csv --name text_adv
	python -m robustdetect.cli cross-eval --modality text --runs toyA=checkpoints/toyA_text_adv toyB=checkpoints/toyB_text_adv --tests toyA=data/text/toyA/test.csv toyB=data/text/toyB/test.csv --out results/cross_dataset_text.json
serve:
	uvicorn app.main:app --reload --port 8000
test:
	pytest -q
