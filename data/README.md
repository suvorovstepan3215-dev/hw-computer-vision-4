# Данные HW4

## Что здесь лежит

- `boards/Image01.png` … `boards/Image20.png` — 20 реальных фотографий одной
  шахматной доски с разных ракурсов/наклонов/расстояний, 640×480, один размер.
  13×12 внутренних углов, клетка 30 мм (0.03 м).
- `measurement-frame.png` — отдельный кадр той же доски (в калибровке не
  участвовал), 640×480; используется для `pose`/`measure`.
- `measure-specs/*.json` — спецификации измерений: K/dist/rvec/tvec из позы,
  пиксельные концы отрезка и известная длина (геометрия печатной доски).

Источник: Camera Calibration Toolbox for Matlab (J.-Y. Bouguet), пример 1,
CaltechDATA: <https://data.caltech.edu/records/jx9cx-fdh55>
(DOI `10.22002/D1.20164`, лицензия CC-BY). Внутри `calib_doc.zip`:
`htmls/calib_example.zip` (20 TIFF) и `htmls/Image_ext.tif`; сконвертировано в
PNG через OpenCV без изменения разрешения. Размер клетки 30 мм указан в
`calib_doc/htmls/example.html` («dX=dY=30mm»); реальная сетка — 13×12 внутренних
углов (14×13 клеток) — определена эмпирически по согласованности калибровки
(см. `REPORT.md`, раздел «Калибровка»).

## Как получены результаты

```powershell
python calib3d.py calibrate --images data/boards --columns 13 --rows 12 --square-m 0.03 -o out/camera.json
python calib3d.py calibrate --images data/boards --columns 13 --rows 12 --square-m 0.03 --max-error 0.35 -o out/camera-clean.json
python calib3d.py pose data/measurement-frame.png --calibration out/camera-clean.json --columns 13 --rows 12 --square-m 0.03 -o out/pose.json
python calib3d.py measure data/measure-specs/measurement-frame-edge_12sq.json
python experiments.py
```

Исходные архивы (zip/TIFF) не коммитятся: в репозитории только подготовленные
PNG. Автофокус/зум на загруженных фото не контролируются (публичный набор),
разрешение у всех кадров одинаковое.
