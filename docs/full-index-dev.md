# Поиск на полном корпусе и проверка FRIDA на кандидатах

Проверка использует пять вопросов из `benchmarks/reviewed-v2/retrievalqa/dev.jsonl`. Первый этап ищет по всем 16 559 фрагментам. Для каждого вопроса сравниваются BM25, dense E5 и их объединение через RRF с глубиной 30. Один вопрос даёт 20 процентных пунктов Recall. Набор использовался при разработке.

## Полный индекс E5

Для всех точек Qdrant проверены идентификатор, исходный текст с метаданными и конечный нормированный вектор размерности 384. Максимальное отклонение нормы от единицы составило 1,8 × 10⁻⁷. Для каждого запроса первая десятка dense-поиска дополнительно сверена с точным перебором всех векторов по косинусному сходству. В архиве есть фрагменты корпуса, база Qdrant, лицензия и контрольные суммы. [Скачать индекс и инструкции по распаковке](https://github.com/mastartseva/NLP_HW3/releases/tag/e5-index-v1) · [Ранги, оценки и независимый пересчёт](../results/full-index-e5-dev.json)

| Метод | Статья в топ-5 | Размеченный фрагмент в топ-5 | MRR по статьям |
|---|---:|---:|---:|
| BM25 | 3/5 | 3/5 | 0,511 |
| Dense E5 | 2/5 | 1/5 | 0,258 |
| BM25 + E5 | 4/5 | 3/5 | 0,625 |

## Локальная сборка FRIDA

На Mac с 8 ГБ памяти сборка FRIDA в FP16 на Metal началась с контрольной точки в 976 фрагментов. При загрузке весов macOS сообщила о критическом давлении на память (уровень 4, индикатор доступной памяти 9%). Процесс остановился до записи следующего батча. В этой контрольной точке нет полного индекса FRIDA. Поиск по всем статьям выше использует E5.

Для машины с достаточной памятью обычная команда `WARHAMMER_ENCODER=frida python -m warhammer index` продолжает совместимую контрольную точку. Корпус также можно разделить между машинами с одной версией кода и модели. Каждая обрабатывает свой номер части от 0 до N−1, затем файлы `part-*.npz` собирают в один каталог. При объединении скрипт сверяет версию корпуса и модели, порядок всех ID, форму и норму каждого вектора. Он создаёт новый каталог индекса после проверки готовой коллекции. Пример для четырёх частей:

```bash
python -m benchmarks.frida_build encode --chunks data/processed/chunks.jsonl --parts 4 --part 0 --directory parts
# Repeat encode for parts 1, 2 and 3 with the same corpus and FRIDA revision.
python -m benchmarks.frida_build assemble --chunks data/processed/chunks.jsonl --parts 4 --directory parts --index data/frida-full
WARHAMMER_ENCODER=frida python -m benchmarks.full_index_dev --index data/frida-full --out data/results/frida-dev.json
```

## Повторение проверки E5

После распаковки укажите `WARHAMMER_DATA` как в инструкции к релизу. Закройте другие процессы, использующие этот же каталог Qdrant Local, и выполните команды из корня проекта.

```bash
export WARHAMMER_ENCODER=e5
python -m warhammer verify-index --index "$WARHAMMER_DATA/index-e5"
python -m benchmarks.full_index_dev --index "$WARHAMMER_DATA/index-e5" --out data/results/e5-dev.json
python -m benchmarks.frida_candidates --source data/results/e5-dev.json --out data/results/frida-candidates-dev.json
```
