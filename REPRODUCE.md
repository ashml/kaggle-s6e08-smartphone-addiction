# Как повторить эксперимент

Команды выполняются из корня репозитория в окружении Python 3.12. Для CPU и стека я использовал Python 3.12.16. Версии основных библиотек закреплены в requirements.txt.

```bash
python -m venv .venv
# PowerShell
.venv\Scripts\Activate.ps1
# Linux и macOS вместо предыдущей команды
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python baseline.py --demo
```

Демо создаёт искусственные данные и пишет OOF и submission в outputs/demo. Его AUC нужен только для проверки запуска.

## Обучение на CPU

Скачайте архив со [страницы данных соревнования](https://www.kaggle.com/competitions/playground-series-s6e8/data). Распакуйте train.csv, test.csv и sample_submission.csv в data/. Оставьте исходный порядок строк.

```bash
python baseline.py
```

Файлы outputs/baseline/oof.csv и outputs/baseline/submission.csv содержат прогнозы для обучения и теста соответственно. Это отдельный контрольный эксперимент, добавленный при подготовке репозитория.

## Обучение шести моделей и стекинг

Каждый блокнот запускается отдельно в Kaggle с подключёнными данными соревнования. Выберите T4, включите интернет для установки пакетов и выполните Save & Run All. Для 03 нужны optuna, catboost, lightgbm, pyarrow и tqdm. Блокноты используют библиотеки образа Kaggle. Его исторические версии и состояние GPU не зафиксированы, поэтому при повторном обучении возможны изменения метрик.

Скачайте файлы из /kaggle/working каждого запуска. Для каждого имени ниже нужны oof_ИМЯ.npy и test_ИМЯ.npy. Храните их непосредственно в соответствующем каталоге.

| Блокнот | Каталог | Имена моделей | Дополнительно |
|---|---|---|---|
| [01](notebooks/01_trees.ipynb) | artifacts/trees | xgb_raw, lgb_raw, cat_raw | local_fold_registry.csv |
| [02](notebooks/02_neural.ipynb) | artifacts/neural | tabm | local_fold_registry.csv |
| [03](notebooks/03_features.ipynb) | artifacts/features | exact_lookup_lgb, exact_fe_cat | сверить режим с results/optuna.json |

Для 01 используйте SMOKE_TEST=False. Для 03 исторический режим FINAL_RUN=False выполняет 12 испытаний на первом фолде. Для нового поиска запускайте его с пустой рабочей директорией, иначе Optuna продолжит сохранённое исследование. Для 02 достаточно выполнить ячейки до сохранения TabM. Остальные нейросети служат для сравнения.

```bash
python pipeline.py
```

Получите outputs/metrics.json, outputs/oof.csv и outputs/own.csv. Сравните с [сохранёнными метриками](results/metrics.json). Для деревьев и нейросетей скрипт сверяет ID и фолды с реестрами. Массивы NPY не содержат ID, поэтому для test и блока 03 порядок нужно сохранять при экспорте.

## Повторение исторических блендов

Этот шаг зависит от пяти внешних тестовых прогнозов. Они не входят в Git. Каждый CSV содержит уникальный id и столбец addicted_label. Порядок файлов важен.

| Файл в data/external | Роль | Уникальных значений в исходном CSV |
|---|---|---:|
| p1.csv | База консенсуса | 291 371 |
| p2.csv | Первый дополнительный прогноз | 296 302 |
| p3.csv | Второй | 294 304 |
| p4.csv | Третий | 296 302 |
| p5.csv | Только на финальном шаге top75k и в консенсусе | 296 302 |

```bash
python pipeline.py --external data/external
# Повторить только смешивание с сохранённым собственным прогнозом
python pipeline.py --external data/external --own artifacts/own.npy
```

Для побайтного повтора нужен исходный вектор test_own_exact_tabm_rankgauss_stack.npy под именем artifacts/own.npy и исходные p1–p5. С другими входами формулы сохраняются, результат изменится. Собственный стек можно обучить без этих файлов.

В проверенном запуске на Windows SHA-256 файлов из outputs совпали с архивными. При других переводах строк хеши CSV изменятся.

```text
910d963bc9ef646d8fdf8e70b47b8a4c324896254db4504286d5908a35173e26  top75k.csv
4bd9fa29f95636025b634b7cb86e9ce5ad92b5cdfbe45beb17a7c4a1f4f40c9a  consensus.csv
```
