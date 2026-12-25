# SGEM · Spatial Graph-based Expression Matching

[![Тесты](https://github.com/KnightParzivalll/SGEM/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KnightParzivalll/SGEM/actions/workflows/ci.yml)
[![Сборка галереи](https://github.com/KnightParzivalll/SGEM/actions/workflows/pages.yml/badge.svg?branch=main)](https://github.com/KnightParzivalll/SGEM/actions/workflows/pages.yml)

SGEM сравнивает изображение математической формулы с кандидатом в виде PNG или LaTeX. Алгоритм сопоставляет компоненты двух пространственных графов. Сиамская сеть [SGEM-MSN](https://huggingface.co/KnightParzivalll/SGEM-MSN) оценивает визуальное сходство пар, а структурная проверка учитывает их расположение. SGEM принимает кандидата или направляет его на проверку. Математическую эквивалентность система не устанавливает.

**[Открыть демо-галерею](https://knightparzivalll.github.io/SGEM/)** · [Собрать локально](docs/performance.md#демонстрационная-галерея)

На девяти синтетических примерах можно изучить соответствия компонентов, сравнить графы и увидеть различия между кандидатом и эталоном.

## Быстрый старт

Для установки нужен [uv](https://docs.astral.sh/uv/). Проект рассчитан на Python 3.12–3.14. Эталонные результаты получены на Linux x86-64 с CPU.

```sh
git clone https://github.com/KnightParzivalll/SGEM.git
cd SGEM
uv sync --frozen
uv run --frozen sgem download model
```

Сравните два изображения из демонстрации в том же окружении Python.

```python
import sgem

result = sgem.compare("demo-inputs/source/syn0548.png", "demo-inputs/candidate/syn0548.png")
print(result.status, result.visual, result.structural, result.similarity)
```

Для сравнения с LaTeX-кандидатом выполните `uv run --frozen sgem setup`. На Linux x86-64 эта команда установит Tectonic и подготовит кэш TeX. [Примеры API и расшифровка результата](docs/method.md) · [Безопасность компиляции](docs/method.md#безопасность-компиляции).

## Воспроизведение результатов

```sh
uv run --frozen sgem evaluate --all
```

Команда загрузит недостающие ресурсы с Hugging Face, проверит SHA-256 и выполнит 4 000 сравнений с опубликованными весами. Для этого достаточно сохранённых рендеров. Сводки появятся в `results/`, интерактивные страницы — в `gallery/`.

| Задача | Документация |
|---|---|
| Подготовить данные вручную, запустить оценку без сети или собрать галерею | [Воспроизведение и CLI](docs/performance.md) |
| Разобраться в источниках, разметке и ограничениях выборок | [Данные](docs/dataset.md) |
| Проверить формулу и изучить сопоставление компонентов | [Метод и API](docs/method.md) |
| Сверить метрики на формулах и парах компонентов | [Результаты](docs/results.md) |
| Обучить SGEM-MSN с нуля и проверить собственные веса | [Обучение](docs/training.md) |

## Эксперименты из статьи

Из корня репозитория на Linux x86-64 с CPU запустите обе проверки одной командой.

```sh
uv run --frozen sgem experiments
```

При первом запуске нужен интернет. Команда загружает проверяемые по SHA-256 веса и данные, готовит Tectonic и выводит результаты в терминал. Дополнительные пакеты устанавливаются через uv только для экспериментов. Для исходной glyph-SNN uv отдельно запускает Python 3.11 с TensorFlow. После первого полного прогона можно добавить `--offline`.

| Только один эксперимент | Что проверяется |
|---|---|
| `uv run --frozen sgem experiments legacy` | SGEM-MSN и [Legacy v2, v3, v4](https://huggingface.co/KnightParzivalll/SGEM-MSN-Legacy) на одних и тех же парах |
| `uv run --frozen sgem experiments visual` | Те же сети, SSIM, Chamfer, HD95, LPIPS (AlexNet), [LETTER](https://huggingface.co/Sharath33/LETTER) и исходная [glyph-SNN](https://github.com/PhilippeMeyer68/glyph-SNN) |
| `uv run --frozen sgem experiments structure` | Два полных прогона SGEM с повторами на 1320 вариантах формул, с проверкой сокращения интервала между ячейками и без неё |

**Пары компонентов.** Из SGEM-Components нужны только test и blind. В ручной выборке исключены восемь пар с совпадениями вырезок с обучением или валидацией. Фиксированные индексы с нуля приведены в [visual.py](experiments/visual.py). Остаются 262 ручные и 3002 автоматически размеченные пары. В `results/experiments/` сохраняются сводки `visual.csv` или `legacy.csv` и оценки каждой пары в `*-scores.csv`. Столбец `tpr3` — максимальная полнота при доле ложных совпадений до 3 % включительно. Для SGEM-MSN и Legacy отдельно показаны TP и FP при пороге 0,90. Интервалы для ROC AUC и её разности с SGEM-MSN (SGEM-MSN минус сравниваемый метод) рассчитаны по 2000 парным бутстреп-выборкам исходных формул. Суффикс `-35` обозначает дополнительный порог бинаризации 35 вместо 0.

**Доступность весов.** Исходная glyph-SNN загружается напрямую с [Google Drive авторов](https://drive.google.com/file/d/1A1nXBWSTOWQbitYCaDXzwZX4FJK55jMy/view). Если Drive ограничит загрузку, положите исходный ZIP без распаковки в `.cache/experiments/glyph.zip`. Мы не распространяем эти веса в репозитории. Веса дообученной glyph-SNN и SGEM-MSN-Legacy-v1 не распространяются. Численные результаты для этих моделей приведены в статье. Режимы обучения Short и Long также не входят в опубликованный набор весов. На сторонние модели и данные распространяются условия их авторов.

**Интервалы между ячейками.** Из архива [UniMER-1M](https://huggingface.co/datasets/wanderkid/UniMER_Dataset) загружаются только 318 PNG по HTTP Range (около 640 КБ сжатых данных). При отсутствии поддержки Range загрузка полного архива не начинается. Для уже распакованного набора задайте `SGEM_UNIMER_IMAGES` равной пути к каталогу `UniMER-1M/images`. В [cases.json](experiments/cases.json) зафиксированы смещения в ZIP, контрольные суммы и варианты LaTeX на основе UniMER-1M с контролируемыми изменениями. Рендеры строятся локально при 300 dpi и сверяются по пикселям. В `results/experiments/structure.csv` столбец `full0` содержит решения без признака интервала, `full` — со всеми признаками. Ожидается допуск 407 из 621 корректной записи в обоих режимах и соответственно 50 и 13 из 699 ошибочных.

## Ресурсы на Hugging Face

- [SGEM-MSN](https://huggingface.co/KnightParzivalll/SGEM-MSN) — модель и опубликованные веса варианта Metric.
- [SGEM-MSN-Legacy](https://huggingface.co/KnightParzivalll/SGEM-MSN-Legacy) — веса версий v2, v3 и v4 для сравнения моделей.
- [SGEM-Components](https://huggingface.co/datasets/KnightParzivalll/SGEM-Components) — обучение и проверка модели на парах компонентов.
- [SGEM-2000-R20](https://huggingface.co/datasets/KnightParzivalll/SGEM-2000-R20), [SGEM-Holdout](https://huggingface.co/datasets/KnightParzivalll/SGEM-Holdout) и [SGEM-Stress](https://huggingface.co/datasets/KnightParzivalll/SGEM-Stress) — оценка формул.

Версии основных ресурсов закреплены в [resources.json](resources.json), дополнительных — в [загрузчике экспериментов](sgem/experiments.py) и [структурном эксперименте](experiments/structure.py). Условия использования данных и весов приведены в их репозиториях.

[Лицензия кода Apache-2.0](LICENSE) · [Цитирование](CITATION.cff)
