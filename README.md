# Blackjack Card Detection (OpenCV)

Blackjack game built with pygame. A webcam and a Keras CNN read the physical playing cards you show it.

## Setup

Python 3.12 on Windows (the game opens the camera with DirectShow).

```
python -m venv .venv
.venv\Scripts\activate
pip install tensorflow==2.18.0 opencv-python==4.10.0.84 pygame==2.6.1 numpy
```

## Model

The game loads `models/card_classifier_new.h5`. Model can be downloaded here https://www.kaggle.com/models/hilmynugroho/deck-of-cards-cnn

## Run

Always run from the project root, because paths are relative to it:

```
python app/game_final.py
```

Use a webcam at index 0 and show cards one at a time. The game starts at a menu, then asks for a bet.

## Layout

| Folder | Contents |
|---|---|
| `app/` | the game (`game_final.py`) and an alternate menu version (`main_menu.py`) |
| `training/` | model training scripts |
| `classify/` | standalone card classification scripts |
| `experiments/` | old scratch and coursework scripts |
| `data/` | card images and the training dataset |
| `samples/` | test images |

## License

MIT, see [LICENSE](LICENSE).

This project was built for a final project as a requirement to complete an Image and Video Processing class. Originally built in 2024
