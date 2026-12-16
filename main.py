import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Задание 1. Десять отзывов о приложении.
data = {
    "text": [
        "Отличный сервис, всё работает быстро и без сбоев",
        "Ужасное приложение, постоянно зависает и вылетает",
        "Поддержка ответила быстро, проблему решили за час",
        "Не рекомендую, потратил деньги зря",
        "Функционал удобный, интерфейс приятный, всё нравится",
        "Дизайн хороший, но тормозит на старом телефоне",
        "Полное разочарование, ничего не работает как надо",
        "Лучшее обновление за год, спасибо разработчикам",
        "Всё супер, приложение стало заметно быстрее",
        "Служба поддержки на высоте, отвечает за пять минут",
    ]
}
df = pd.DataFrame(data)
print("=== Задание 1: отзывы ===")
print(df)

# Задание 2. Размечаем отзывы: 1 — позитивный, 0 — негативный.
labels = [1, 0, 1, 0, 1, 1, 0, 1, 1, 1]
df["label"] = labels
print("\n=== Задание 2: разметка ===")
print(df[["text", "label"]])

# Задание 3. Считаем длину каждого отзыва.
df["text_length"] = df["text"].str.len()
print("\n=== Задание 3: длина текста ===")
print(df[["text", "text_length"]])

# Задание 4. Считаем количество слов.
df["word_count"] = df["text"].str.split().str.len()
print("\n=== Задание 4: количество слов ===")
print(df[["text", "text_length", "word_count"]])

# Задание 5. Проверяем баланс классов.
balance = df["label"].value_counts().sort_index()
print("\n=== Задание 5: баланс классов ===")
print(balance)
total = len(df)
positive = int((df["label"] == 1).sum())
negative = int((df["label"] == 0).sum())
print(f"Позитивных: {positive} из {total} ({positive / total * 100:.1f}%)")
print(f"Негативных: {negative} из {total} ({negative / total * 100:.1f}%)")
print("Вывод: датасет немного несбалансирован: позитивных отзывов больше (70%), чем негативных (30%).")

# Задание 6. Оставляем числовые признаки и целевую переменную.
final = df[["text_length", "word_count", "label"]].copy()
final.to_csv("labeled_dataset.csv", index=False, encoding="utf-8-sig")
print("\n=== Задание 6: итоговый датасет ===")
print(final)
print("Файл labeled_dataset.csv сохранён.")

# Задание 7 (бонус). Признак: есть ли в отзыве восклицательный знак.
# Он может показывать эмоциональность текста.
df["has_exclamation"] = df["text"].str.contains("!", regex=False).astype(int)
print("\n=== Задание 7: дополнительный признак ===")
print(df[["text", "has_exclamation"]])

# Задание 8 (бонус). Строим график распределения классов.
os.makedirs("images", exist_ok=True)
balance.plot(kind="bar", color=["indianred", "seagreen"])
plt.title("Баланс классов")
plt.xlabel("Метка")
plt.ylabel("Количество отзывов")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("images/classes.png", dpi=150)
plt.close()
print("График сохранён в images/classes.png")
