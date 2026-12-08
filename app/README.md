---
title: Intent Recognition Assistant
emoji: 💬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: mit
short_description: 150 intents plus out-of-scope detection (CLINC150)
---

# Intent Recognition Assistant

Chat with an assistant that understands **150 intents** across 10 domains (banking, credit cards, travel, work, home, kitchen and dining, auto and commute, utility, small talk, meta) and politely declines anything out of scope.

- **Model:** word and character features with logistic regression, the best of the 10 models compared in the full project. It trains automatically when the Space starts (about a minute).
- **Out-of-scope detection:** a confidence threshold tuned on the validation set. You can move it live with the slider.
- **Action layer:** a demo bank account and working tools (time, date, timers, calculator, unit conversion, lists and reminders), so the assistant actually answers.

Full analysis, including exploratory data analysis, neural networks, transformers, error analysis and error metrics: [github.com/aryan180404/intent](https://github.com/aryan180404/intent)

Built by Aryan Agarwal, College of Engineering Pune. Dataset: Larson et al. (2019), CLINC150, Creative Commons Attribution 3.0.
