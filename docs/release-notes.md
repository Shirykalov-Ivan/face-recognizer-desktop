## Скачать

- **Проект** — выберите **Source code (zip)** или **Source code (tar.gz)** в разделе Assets. В архив входят исходники, модели YuNet и SFace и инструкции по запуску.
- **Тестовые фотографии** — [att_faces.zip](https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip) с сайта Кембриджского университета. Для работы со своими фотографиями этот архив не нужен.

## Проверить на демоданных

После установки зависимостей откройте каталог с `main.py` и выполните команды в виртуальном окружении.

```bash
python demo_data/setup_orl.py --archive /path/to/att_faces.zip
python demo_data/run_demo.py
```

Замените `/path/to/att_faces.zip` на путь к скачанному архиву. Если запустить первую команду без `--archive` и пути, скрипт сам скачает набор.

Фотографии — [AT&T Database of Faces (ORL)](https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html), AT&T Laboratories Cambridge. В демо используются 80 эталонов и 320 снимков для поиска.
