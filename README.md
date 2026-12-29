# GrumpifyCat

Translate a cat portrait from Russian Blue to Grumpy Cat or back using two PyTorch generators trained on unpaired photos.

[Technical report](report.md) · [Colab training](train.ipynb) · [Evaluation and export](evaluate.ipynb)

![Epoch 50, two rows showing original, translated and reconstructed photos](preview.jpg)

**Epoch 50 training preview.** Read each row from left to right as original, translation and reconstruction. The first row starts with a Russian Blue. The second starts with a Grumpy Cat.

## Run the app

Use Python 3.11 or 3.12 in a virtual environment. From the project directory run

```bash
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open [localhost:8000](http://localhost:8000). Select a file, choose a direction and click **Translate**. Compare the images side by side and download the PNG.

**Weights are external to this submission.** The page displays the recorded examples immediately. Live translations require the two exported state dictionaries in `weights/G_AB.pth` and `weights/G_BA.pth`. Without the requested file the API returns HTTP 503. The application runs inference on CPU and does not persist uploads.

## Reproduce or use a saved checkpoint

1. With an existing epoch-50 checkpoint, skip training. Otherwise upload [train.ipynb](train.ipynb) to Colab, choose a GPU, mount Drive and run the cells in order. This notebook consolidates the project’s recorded training code. It downloads the [Berkeley dataset](https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/grumpifycat.zip) and saves progress to `MyDrive/GrumpifyCat/checkpoints/run01/latest.pt`. Choose a new run directory for a separate experiment.
2. Run [evaluate.ipynb](evaluate.ipynb) in Colab. It expects the epoch-50 file above. If you saved a separate backup, change the source path to that backup. It writes `evaluation_050.zip` containing both generators, a loss plot, translation grids and CSV files.
3. Create a local directory named `weights`, copy both .pth files there and start the server. Restart the server after changing weights.

## API

`POST /translate` accepts multipart form fields `image` (JPEG, PNG or WebP up to 8 MiB and 16 megapixels) and `direction` (`AtoB` or `BtoA`). The response contains a base64 PNG in `generated_image` plus direction, model, size and format in `metadata`.

```bash
curl -F "image=@cat.jpg" -F "direction=AtoB" http://localhost:8000/translate
```

See [interactive API docs](http://localhost:8000/docs).
