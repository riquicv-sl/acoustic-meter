# Acoustic Meter

Software de medición acústica (IEC 61672 / IEC 61260). Estado: DSP core + tests; UI Fase 1 escrita (sin ejecutar).

    pip install -e ".[gui,dev]"
    pytest                       # tests del núcleo DSP
    python -m acoustic_meter.main

Arquitectura MVC: `core/` (modelo DSP, sin GUI), `audio/` (adquisición), `controllers/`, `ui/` (vista).
