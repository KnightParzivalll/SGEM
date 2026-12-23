# Воспроизведение результатов SGEM

## Полный прогон

Из корня репозитория выполните команды с [uv](https://docs.astral.sh/uv/) и Python 3.12–3.14 на Linux x86-64.

```sh
uv sync --frozen
uv run --frozen sgem setup --benchmarks --no-tectonic
uv run --frozen sgem evaluate --all
```

Вторая команда позволяет заранее подготовить модель и все три набора формул. Её можно пропустить при наличии сети. Команда `evaluate` сама проверяет ресурсы. Повторное обучение и компиляция LaTeX не требуются.

По умолчанию `evaluate` использует опубликованные веса (`--model reference`). Для проверки пар компонентов командой `evaluate-model` укажите этот вариант явно. Без параметра она ищет [собственные веса](training.md) в `runs/metric/`.

```sh
uv run --frozen sgem evaluate-model --model reference
```

Эта команда дополнительно загрузит [SGEM-Components](https://huggingface.co/datasets/KnightParzivalll/SGEM-Components) и запишет результаты для `manual/test` и `blind/test` в `results/components.json`. Сравните их с [контрольными метриками](../evaluation/components.json).

## Откуда берутся файлы

SGEM проверяет файлы внутри проекта по SHA-256. Соседние каталоги не просматриваются. Если файла нет или его контрольная сумма не совпадает, загрузчик использует явно заданный источник. Без него загрузчик обращается к Hugging Face, если разрешён доступ к сети.

### Локальный источник

Укажите общий каталог, в котором находятся папки нужных репозиториев. Сохраняйте их имена и внутреннюю структуру. Для оценки формул нужны модель и три набора формул из таблицы ниже. Для обучения достаточно SGEM-Components.

```sh
uv run --frozen sgem setup --benchmarks --no-tectonic --source /path/to/resources
uv run --frozen sgem download components --source /path/to/resources
```

Вторая команда нужна только для обучения и оценки пар. Вместо `--source` можно задать переменную `SGEM_SOURCE`. При явном источнике SGEM не обращается к Hugging Face. Зависимости uv и Tectonic устанавливаются отдельно и могут требовать сети. После подготовки можно убрать параметр или переменную.

### Ручное размещение

Скопируйте содержимое нужных репозиториев в следующие каталоги относительно корня SGEM. Список файлов указан в [resources.json](../resources.json).

| Репозиторий | Каталог внутри проекта |
|---|---|
| [SGEM-MSN](https://huggingface.co/KnightParzivalll/SGEM-MSN) | `.cache/resources/SGEM-MSN/` |
| [SGEM-2000-R20](https://huggingface.co/datasets/KnightParzivalll/SGEM-2000-R20) | `.cache/resources/SGEM-2000-R20/` |
| [SGEM-Holdout](https://huggingface.co/datasets/KnightParzivalll/SGEM-Holdout) | `.cache/resources/SGEM-Holdout/` |
| [SGEM-Stress](https://huggingface.co/datasets/KnightParzivalll/SGEM-Stress) | `.cache/resources/SGEM-Stress/` |
| [SGEM-Components](https://huggingface.co/datasets/KnightParzivalll/SGEM-Components) | `data/components/` |

Если у вас только файл опубликованных весов, задайте `SGEM_MSN_PATH` с абсолютным путём к `SGEM-MSN.pt`. Контрольная сумма должна совпасть с эталонной. Для восстановления выборок из локальных Parquet выполните `uv run --frozen sgem setup --benchmarks --no-tectonic`. Уже восстановленные выборки в `data/r20/`, `data/holdout/` и `data/stress/` используются после проверки.

### Hugging Face

[resources.json](../resources.json) фиксирует адрес и SHA коммита каждого ресурса. Загрузки с Hugging Face проверяются по SHA-256. При временной сетевой ошибке загрузчик повторяет запрос до двух раз. При несовпадении SHA-256 загрузка прерывается. При повторном запуске используются локальные файлы с совпадающими контрольными суммами.

## Отдельные операции

```sh
uv run --frozen sgem download model
uv run --frozen sgem download holdout
uv run --frozen sgem evaluate --dataset holdout --workers 4
uv run --frozen sgem gallery --all
uv run --frozen sgem download components
```

Имена выборок — `r20` (по умолчанию), `holdout`, `stress`. По умолчанию работают два процесса. Команда `gallery` обновляет страницы по сохранённым записям. При отсутствии страницы или файлов детализации она выполняет расчёт. Для проверки метрик после изменения алгоритма всегда запускайте `evaluate`.

## Проверка и повторный запуск

Первичная установка требует сети для зависимостей uv, включая изолированный PyArrow для восстановления выборок. При включённом Tectonic дополнительно загружаются компилятор и пакеты TeX. После подготовки всех выборок можно повторить расчёт без сети.

```sh
uv run --offline --frozen sgem evaluate --all --offline
```

Загрузки хранятся в `.cache/resources/`, рабочие выборки в `data/`. При повреждении восстановленной выборки перенесите её каталог за пределы проекта и повторите установку. Существующие выборки автоматически не перезаписываются.

Для каждого набора в `results/<набор>/` создаются сводка `summary.json`, групповые метрики `groups.csv` и записи `formulas.csv`. При использовании опубликованных весов расхождение сводки или групповых метрик с эталоном в `evaluation/` прерывает прогон с ошибкой. Результаты останутся доступны для анализа. Время выполнения зависит от оборудования. [Эталонные результаты](results.md).

Полные галереи содержат изображения наборов. Перед распространением проверьте условия соответствующих источников.

## Галереи и тесты

После полного прогона откройте в браузере `gallery/index.html` для SGEM-2000-R20, `gallery/holdout.html` для SGEM-Holdout или `gallery/stress.html` для SGEM-Stress. При переносе страницы сохраняйте рядом одноимённый каталог с суффиксом `_data`. [Разбор примера и экспорт SVG](method.md#иллюстрации).

### Демонстрационная галерея

После публикации откройте в репозитории GitHub раздел **Deployments → github-pages** и перейдите по ссылке последнего успешного развёртывания. Для просмотра достаточно браузера.

Для локальной сборки и запуска тестов после `uv sync --frozen` выполните команды из корня проекта. Для [девяти синтетических примеров](../demo-inputs/manifest.json) нужны опубликованные веса SGEM-MSN. Скачивать наборы формул и устанавливать Tectonic не требуется.

```sh
uv run --frozen sgem download model
uv run --frozen python -m pytest -q
uv run --frozen python scripts/demo.py --output site
```

Откройте `site/index.html` в браузере. Скрипт обрабатывает изображения из `demo-inputs/` и создаёт страницу вместе с каталогом `site/index_data/`. При переносе копируйте весь каталог `site/`. Git его игнорирует. Примеры иллюстрируют разные исходы проверки и не подходят для оценки качества.

[CI](../.github/workflows/ci.yml) запускает тесты при push и pull request. [Сборка GitHub Pages](../.github/workflows/pages.yml) запускается при push в `main` или вручную. Публикация выполняется только из `main` и включает только содержимое `site/`.
