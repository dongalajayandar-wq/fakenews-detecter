# Training data

This app's baseline is designed for the **ISOT Fake News Dataset**, published by the University of Victoria ISOT Research Lab. It contains separate `True.csv` and `Fake.csv` files with `title` and `text` columns. The source README describes Reuters articles for the truthful class and articles gathered from outlets flagged as unreliable for the fake class. Most examples are political or world news from 2016–2017, so this dataset has source, topic, and time-period bias.

Run `python -m dataset.download_dataset` from the project root to fetch and unpack the files from the [ISOT Research Lab](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/). Alternatively, download them manually and place `True.csv` and `Fake.csv` in this folder. Keep the raw data out of version control. Then run `python -m models.train_model`. The script removes duplicate text and cross-label conflicts, makes a stratified 80/20 split, fits TF-IDF only inside the training pipeline, reports held-out metrics, records the source-file hashes, and saves the fitted pipeline under `models/saved_model/`.

The labels are dataset labels, not ground truth for new claims. A classifier trained on this corpus can learn publisher, topic, and period cues. Its score is the model's preference between the two learned classes; it is not the chance that an article is true. The app does not establish factual accuracy.

For a different CSV, provide the true and fake files with `--real` and `--fake`. The expected title and text headers are `title` and `text`; override them with `--title-column` and `--text-column` as needed.

Attribution: Ahmed, Traore & Saad, “Detecting opinion spams and fake news using text classification,” *Journal of Security and Privacy* (2018), and “Detection of Online Fake News Using N-Gram Analysis and Machine Learning Techniques” (2017).

