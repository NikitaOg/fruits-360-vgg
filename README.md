# VGG16 на Fruits-360 — Transfer Learning

**Студент:** Огуречников Никита Максимович, группа **МОм-25-1**.

Учебный проект по дисциплине «Нейронные сети», тема №10.
Классификация 131 класса фруктов, овощей и ягод с использованием
предобученной VGG16 (веса ImageNet) и переноса обучения.

Работа выполнена в Google Colab на GPU NVIDIA T4. Отчёт, код, графики и
выводы находятся в одном ноутбуке:
[`notebooks/vgg16_fruits360_colab.ipynb`](notebooks/vgg16_fruits360_colab.ipynb).

## Результаты

Все метрики считаются по **незатронутому** разбиению `Test` датасета
Fruits-360 (22 688 изображений). Время обучения замеряется `time.time()`
вокруг `model.fit()` — обязательное требование методички.

| Работа | Модель | Вход | Обуч. параметров | Test accuracy | Время |
|--------|--------|------|------------------|---------------|-------|
| Тема 8 | FNN baseline (512-256-128, BN) | 48×48 | 3.72 млн | 0.9079 | 361.5 с |
| Тема 8 | CNN демо (3 Conv + GAP) | 100×100 | 0.16 млн | 0.9675 | 233.7 с |
| Тема 9 | CNN 4 блока (32/64/128/256, BN) | 100×100 | ~2.9 млн | **0.9901** | **248.3 с** |
| Тема 9 | CNN + аугментация | 100×100 | ~2.9 млн | 0.9860 | 870.4 с |
| **Тема 10** | **VGG16 TL (база заморожена)** | **224×224** | **0.33 млн / 15.06 млн** | 0.9845 | 4990.7 с (15 эпох) |
| Тема 10 | VGG16 TL + fine-tuning block5 | 224×224 | 7.41 млн / 15.06 млн | 0.9833 | 1925.4 с (5 эпох) |
| Тема 10 | VGG19 TL | 224×224 | 0.33 млн / 15.7 млн | 0.9618 | 1825.6 с (10 эпох) |

**Главный вывод темы 10:** VGG16 с переносом обучения (0.9845) не превзошла
собственную CNN из темы №9 (0.9901), которая обучилась за 248 с, тогда как
замороженная VGG16 заняла 4991 с, то есть в 20 раз дольше. Fine-tuning
block5 accuracy снизил (0.9833), VGG19 показала наименьший результат
(0.9618). На Fruits-360 (плоды сняты на однородном фоне под 360°) ёмкости
компактной сети более чем достаточно, а глубокая база ImageNet даёт только
стоимость вычислений.

Тема №9 опубликованы:
[cnn-fruits360 (тема 9)](https://github.com/NikitaOg/cnn-fruits360).

## Архитектура основной модели

```
Input(224, 224, 3)                      сырые 0-255, нормализация встроена в VGG16
└── VGG16(weights="imagenet", include_top=False)   14.7 млн, trainable = False
    ├── GlobalAveragePooling2D          512 признаков вместо 25 088 после Flatten
    ├── Dense(512, relu)                
    ├── Dropout(0.5)                    
    └── Dense(131, softmax)             131 класс Fruits-360
```

Обучается только голова: **0.33 млн** параметров из **15.06 млн** (2.2 %).
Классическая VGG16 с нуля собирается в разделе 6 ноутбука как демонстрация
и сверяется с первоисточником (138 357 548 параметров для 1000 классов),
но не обучается: 138 млн весов на 54 тыс. изображений дают переобучение,
а стоимость эпохи на T4 делает прогон непрактичным.

## Воспроизведение

### Данные

Датасет **не коммитится** в репозиторий: архив занимает ~800 МБ, что
превышает разумные пределы git. Ноутбук скачивает его сам по официальной
ссылке:

```
https://github.com/Horea94/Fruit-Images-Dataset/archive/refs/heads/master.zip
```

Важно: в архиве **то два** разбиения, `Training` (67 692) и `Test` (22 688).
Папки `Validation` нет — валидация выделяется из `Training` через
`validation_split=0.2` (54 154 train / 13 538 val).

### Запуск в Colab

1. Открыть [`notebooks/vgg16_fruits360_colab.ipynb`](notebooks/vgg16_fruits360_colab.ipynb)
   в Google Colab (или загрузить локальную копию).
2. Среда выполнения → Изменить тип → **T4 GPU**.
3. Выполнить все ячейки. Фактический прогон: ~2.4 ч чистого обучения
   (TL 83 мин, fine-tuning 32 мин, VGG19 30 мин) плюс оценка и бонусные
   разделы; fine-tuning и VGG19 отключаются флагами `RUN_FINETUNE` /
   `RUN_VGG19`.
4. В разделе 14 скачается `theme10_results.zip` с полной моделью, графиками,
   метриками, логами и исполненным ноутбуком.

### Загрузка обученной модели

Модель VGG16 TL с GlobalAveragePooling вместо классических FC-слоёв весит
60 МБ и проходит под лимит GitHub (100 МБ на файл): полная `.keras`
опубликована как `models/best_vgg16_tl.keras` и загружается одним вызовом
`keras.models.load_model()`. Дополнительно в git лежат веса головы
`vgg16_tl_head.npz` (1.2 МБ) и `class_names.txt`, этим путём восстановления
(база ImageNet + голова) пользуется раздел 15 ноутбука. Fine-tuned-версии
(114 МБ вместе с состоянием оптимизатора) сверх лимита, остаются в архиве
Colab.

```python
import numpy as np, urllib.request, tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import VGG16

RAW = "https://raw.githubusercontent.com/NikitaOg/fruits-360-vgg/main"
urllib.request.urlretrieve(f"{RAW}/models/class_names.txt", "class_names.txt")
class_names = open("class_names.txt", encoding="utf-8").read().splitlines()
urllib.request.urlretrieve(f"{RAW}/models/vgg16_tl_head.npz", "head.npz")
head = np.load("head.npz")

base = VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base.trainable = False
x = keras.layers.GlobalAveragePooling2D()(base.output)
x = keras.layers.Dense(512, activation="relu", name="dense_512")(x)
x = keras.layers.Dropout(0.5)(x)
out = keras.layers.Dense(len(class_names), activation="softmax", name="pred")(x)
model = keras.Model(base.input, out)
for name in ["dense_512", "pred"]:
    model.get_layer(name).set_weights([tf.constant(head[f"{name}/kernel"]),
                                       tf.constant(head[f"{name}/bias"])])

from PIL import Image
img = Image.open("photo.jpg").convert("RGB").resize((224, 224), Image.BILINEAR)
proba = model.predict(np.asarray(img, dtype="float32")[None, ...], verbose=0)[0]
print(class_names[int(proba.argmax())], round(float(proba.max()), 4))
```

Вход подаётся в диапазоне **0–255 без деления на 255**: в Keras 3 модель
`VGG16(weights="imagenet")` включает слой предобработки самостоятельно,
и ручной `Rescaling(1/255)` привёл бы к двойной нормализации.

## Структура репозитория

```
README.md
requirements.txt
.gitignore
notebooks/
    vgg16_fruits360_colab.ipynb     ноутбук-отчёт (38 ячеек, 19 разделов)
models/
    best_vgg16_tl.keras             полная модель TL (60 МБ)
    vgg16_tl_head.npz               веса головы (~1.2 МБ)
    class_names.txt                 131 класс по порядку
reports/
    *.png                           графики обучения, матрицы ошибок, активации
    *.csv                           метрики, топ путаницы, сверка инференса
    classification_report.txt       по всем 131 классам
    experiments_summary.csv         сводка экспериментов темы 10
logs/
    history_*.csv                   обучение по эпохам
    train_time_*.txt                замер времени (обязательное требование)
```

В git не попадают: датасет (~800 МБ), модели сверх лимита 100 МБ
(`best_vgg16_ft.keras` и `fruits360_vgg16_tl.keras`, по 114 МБ; бонусная
`best_vgg19_tl.keras`, 83 МБ), кеш-папки датасетов. См. `.gitignore`.

## Ключевые инженерные решения

**Кеширование датасетов отключено полностью.** Изображение 224×224×3 в
float32 занимает 601 КБ, поэтому `.cache()` на train потребовал бы **32.6 ГБ**
RAM при лимите бесплатного Colab ~12.7 ГБ. В теме №9 (100×100) кеш был
возможен и оправдан; здесь это привело бы к неминуемому OOM. Использован
только `.prefetch(tf.data.AUTOTUNE)`.

**Перемешивание добавлено в цепочку датасета**, а не только в аргумент
`image_dataset_from_directory(shuffle=True)`: в Keras 3 этот аргумент
игнорируется, о чём в лог выводится предупреждение.

**Матрица ошибок строится с явным `labels=range(131)`.** Без этого
пропущенный класс сузил бы матрицу, и индексы «16 худших классов» съехали бы
относительно `class_names`.

**Самовосстановление после перезапуска рантайма.** Раздел 15 (загрузка из
репозитория) восстанавливает `class_names`, `build_head` и `predict_image`
из файлов и повторных определений при `NameError`, поэтому ячейка переживает
любой порядок запуска.

## Зависимости

См. `requirements.txt`. Проверено в Colab: Python 3.13, TensorFlow 2.x,
Keras 3, GPU T4.
