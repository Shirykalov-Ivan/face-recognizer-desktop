# Демо на фотографиях ORL

[AT&T Database of Faces](https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html)
(ранее ORL Database of Faces) содержит 400 портретов 40 человек.
Исходные снимки в формате PGM имеют размер
92 × 112 пикселей. Источник — AT&T Laboratories Cambridge, ранее Olivetti Research Laboratory.

Для каждого участника скрипт использует первые два снимка как эталоны, а остальные
восемь отправляет в архив. Всего получается 80 эталонов и 320 снимков для поиска.
Групповых фотографий в этом наборе нет.

## Запуск

Выполните команды из корня проекта после [установки зависимостей](../README.md#установка-и-запуск).

**Linux и macOS**

```bash
.venv/bin/python demo_data/setup_orl.py
.venv/bin/python demo_data/run_demo.py
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe demo_data\setup_orl.py
.\.venv\Scripts\python.exe demo_data\run_demo.py
```

Для запуска без графического сеанса передайте `--prepare-only` скрипту
`run_demo.py`. При первом запуске он создаст `demo_data/demo_index.sqlite3`.
При повторном запуске пропустит неизменённые файлы. Рабочая база приложения
при этом не открывается.

Во вкладке «Поиск» введите «Участник 01». Для проверки результата сравните номер
карточки с номером в имени файла. Например, `subject_01_photo_03.pgm` —
третий снимок первого участника.

## Загрузка из локального архива

**Готовый набор `face_recognizer-orl.zip`.** Распакуйте его в каталог с
`main.py`. Файлы должны попасть в `demo_data/references/` и `demo_data/archive/`.
Сразу запустите `python demo_data/run_demo.py`. Подготовка через `setup_orl.py`
для этого архива уже выполнена.

**Оригинал [att_faces.zip](https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip).**
Передайте файл скрипту без распаковки.

```bash
python demo_data/setup_orl.py --archive /path/to/att_faces.zip
python demo_data/run_demo.py
```

Скрипт проверяет SHA-256 оригинального `att_faces.zip`
(`509d763bd2276aa054d260d7f1000e8be212738134f2f83d8ff13bc2adf1c8ec`),
затем копирует файлы в `references/` и `archive/`. Если файл с таким именем
уже есть и его содержимое отличается, скрипт остановится без перезаписи.

Фотографии и демо-база остаются локальными. Лицензия MIT из корня проекта
относится к коду. Условия использования фотографий см. на странице источника.
