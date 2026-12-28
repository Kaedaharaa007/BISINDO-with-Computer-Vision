# BISINDO Lens

A web app for learning the BISINDO (Indonesian Sign Language) alphabet with your webcam. It reads hand signs from A to Z and has a learning mode and a game.

Try it here: https://kaedaharaa007.github.io/BISINDO-with-Computer-Vision/

Open the link in Chrome or Edge, click **Start camera**, and show a sign.

## How it works

1. The webcam takes a picture of your hands.
2. MediaPipe finds 21 points on each hand.
3. The points are normalized into 84 numbers.
4. An MLP model predicts the letter.

The model has two Dense layers (128 and 64, ReLU), Dropout 0.3, and a Softmax output for 26 letters.

## Results

Model v4 got 100% accuracy on 260 test images. Some test images were also in the training data, so we removed the duplicates and trained the same model again. That gave about 99%.

All photos come from one person in one room. Accuracy can be lower for other people, left-handed users, or dark rooms.

## Files

- `collect_imgs.ipynb`: takes photos with the webcam
- `create_dataset.ipynb`: turns the photos into 84 features
- `train_MLP.ipynb`: trains and tests the model
- `model/`: model v1 to v4
- `website/`: the first website and the FastAPI backend
- `game/`: learning mode and game

The dataset is not included because the photos show a person's face.

## Run the first website

You need Docker.

```bash
cd website/backend
docker compose up --build
```

Then open `website/frontend/index.html` in your browser.

## Tests

The backend tests are in `website/backend/test_backend.py`.
