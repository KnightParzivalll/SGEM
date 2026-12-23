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

## Ресурсы на Hugging Face

- [SGEM-MSN](https://huggingface.co/KnightParzivalll/SGEM-MSN) — модель и опубликованные веса варианта Metric.
- [SGEM-Components](https://huggingface.co/datasets/KnightParzivalll/SGEM-Components) — обучение и проверка модели на парах компонентов.
- [SGEM-2000-R20](https://huggingface.co/datasets/KnightParzivalll/SGEM-2000-R20), [SGEM-Holdout](https://huggingface.co/datasets/KnightParzivalll/SGEM-Holdout) и [SGEM-Stress](https://huggingface.co/datasets/KnightParzivalll/SGEM-Stress) — оценка формул.

Версии ресурсов закреплены в [resources.json](resources.json). Условия использования данных и весов приведены в их репозиториях.

[Лицензия кода Apache-2.0](LICENSE) · [Цитирование](CITATION.cff)
