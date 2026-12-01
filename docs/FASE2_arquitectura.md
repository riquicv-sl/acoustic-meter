# Fase 2: Arquitectura de FFT, espectro, calibración y ponderaciones

**Proyecto:** Acoustic Meter · **Versión del documento:** 1.0 (2026-11-25) · **Base:** núcleo DSP v0.2 (auditado, 27 tests)
**Referencias funcionales:** *SpectraPLUS 5 Users Guide* (cap. 7, 8 y 9). ARTA no se consultó para esta fase.

Todo lo numérico de este documento (tablas de ventanas, factores de escala, relación de Parseval) se **verificó con código** antes de escribirlo. Donde un valor viene de memoria o de otra fuente, se indica.

---

## 1. Alcance de la Fase 2

| # | Entregable | Módulo | Estado |
|---|-----------|--------|--------|
| 1 | Ventanas FFT con constantes (CG, ENBW) | `core/windows.py` | **implementado (v0.3)** |
| 2 | Espectro de banda angosta con escalas amplitud / RMS / potencia / PSD / ASD | `core/spectrum.py` | **implementado (v0.3)** |
| 3 | Promediado (lineal, exponencial, infinito) y retención de picos | `core/averaging.py` | **implementado (v0.4)** |
| 4 | Calibración y compensación de micrófono | `core/calibration.py` | **implementado (v0.5)** |
| 5 | Bandas 1/1 y 1/3 desde la FFT y validación cruzada | `core/fftbands.py`, `tests/test_crossvalidation.py` | **implementado (v0.6)** |
| 6 | Vista de espectro en tiempo real (RTA) y espectrograma | `ui/spectrum_view.py`, `ui/spectrogram_view.py` | **escrito (v0.7), sin ejecutar con Qt real** |
| 7 | Diálogo de calibración | `ui/calibration_dialog.py` | **escrito (v0.7), sin ejecutar con Qt real** |
| 8 | Cadena de análisis y lógica de visualización sin Qt | `controllers/spectrum_pipeline.py`, `ui/display_logic.py` | **implementado y probado (v0.7)** |

Fuera de alcance (Fase 3 en adelante): analizador de octavas en la UI, exportación de reportes, fase y función de transferencia de dos canales.

---

## 2. Decisiones de diseño

### 2.1 Dónde se calcula la FFT

| Opción | Ventaja | Inconveniente | Decisión |
|--------|---------|---------------|----------|
| FFT a la tasa de entrada (48 kHz) | Menos CPU; no hay información útil sobre 24 kHz | Distinta tasa que el sonómetro | **Elegida** |
| FFT a la tasa interna (96 kHz) | Misma señal que el sonómetro | Duplica la CPU sin ganar información | Descartada |

La ponderación espectral A/C/Z **no usa filtros digitales**: se suma en dB la respuesta analítica `weighting_response_db(f_k)` a cada línea. Así no hay alabeo de la transformada bilineal y el espectro ponderado es exacto a cualquier frecuencia.

### 2.2 Octavas: filtros o FFT

SpectraPLUS deriva las bandas de octava repartiendo las líneas de la FFT entre las bandas (cap. 8, *Octave Scaling*); por eso el número de bandas depende del tamaño de la FFT (16384 puntos → 31 bandas de 1/3). Es práctico, pero no es el método de la IEC 61260.

| Criterio | Banco de filtros (ya implementado) | Bandas desde FFT |
|----------|-----------------------------------|------------------|
| Conformidad IEC 61260 | Sí (Butterworth, base 10) | No demostrable |
| Resolución en bajas frecuencias | Fija por banda | Limitada por N |
| Costo | Medio (9,6 % CPU medido con 1/3 de octava) | Bajo |
| Uso en el software | **Mediciones normadas** | **Vista rápida**, rotulada «no normativo» |

### 2.3 Ventanas

Constantes calculadas con `scipy.signal.windows` (N = 4096, ventana periódica). El escalopeo es la pérdida de amplitud de un tono situado a medio bin; se midió con un tono real.

| Ventana | CG (ganancia coherente) | ENBW (bins) | Escalopeo (dB) | Uso recomendado |
|---------|------------------------|-------------|----------------|-----------------|
| Rectangular (Uniform) | 1,000 | 1,00 | 3,92 | Señales síncronas, máxima resolución |
| **Hann** | 0,500 | 1,50 | 1,42 | **Por defecto**: ruido y análisis general |
| Blackman-Harris | 0,359 | 2,00 | 0,83 | Gran rango dinámico, distorsión |
| Flat-top | 0,216 | 3,77 | 0,01 | Amplitud exacta de tonos |
| Kaiser (β = 14) | 0,332 | 2,16 | 0,71 | Compromiso ajustable |

SpectraPLUS ofrece además Bartlett, Hamming y Parzen. Su guía recomienda Hanning o Blackman para ruido y distorsión, y Flat-top para amplitud de alta exactitud; la elección por defecto coincide con esa recomendación.

### 2.4 Interpolación de la compensación de micrófono

SpectraPLUS interpola con spline cúbica y advierte en su propio manual de «excursiones inesperadas». Se usará interpolación **PCHIP en frecuencia logarítmica**, que no sobreoscila. El formato de archivo (dos columnas: Hz y dB, con `;` para comentarios) se mantiene compatible con el de SpectraPLUS.

Comportamiento implementado (`MicCompensation`): la tabla pasa exactamente por sus puntos; fuera de su rango **se mantiene el valor del extremo** (no se extrapola); la continua (0 Hz) toma el offset del primer punto; el comentario `;SPLINE OFF` cambia a interpolación lineal en log f; se aceptan separadores de tabulador o espacios y coma decimal (`2,25`); se rechazan tablas con menos de 3 puntos, frecuencias repetidas, decrecientes, nulas o no finitas, indicando la línea del error. Una prueba con un escalón de 0 a 10 dB confirma que PCHIP no sobreoscila (la curva queda entre 0 y 10 dB y es monótona).

### 2.5 Ponderación digital A/C con corrección de alabeo (auditoría #005, H-013)

La transformada bilineal hace que la respuesta digital en $f$ sea la analógica en

$$f_a=\frac{f_s}{\pi}\tan\!\left(\frac{\pi f}{f_s}\right)$$

(a 20 kHz con $f_s=96$ kHz, $f_a=23{,}4$ kHz: la curva cae antes de lo debido). Opciones comparadas:

| Opción | Ventaja | Inconveniente | Decisión |
|--------|---------|---------------|----------|
| Bilineal directa (diseño anterior) | Simple | Error de −2,10 dB a 20 kHz (96 kHz) | Descartada |
| Pre-alabeo en una frecuencia | Exacta en un punto | Empeora el resto; en A hay 4 polos distintos | Descartada |
| **Ajuste de polos y ceros de alta frecuencia por mínimos cuadrados en dB** | Error ≤ 0,03 dB en 10 Hz–20 kHz; misma estructura (secciones SOS) | Coeficientes calculados numéricamente | **Elegida** |

Se ajustan las frecuencias de los polos reales y la posición de los 2 ceros que la bilineal fija en Nyquist, sobre 10 Hz–máx(20 kHz; 0,4 $f_s$). Los coeficientes de 88,2, 96, 176,4 y 192 kHz están incrustados; otras tasas se ajustan al vuelo (~1 s). Los polos siguen siendo reales y estables ($|z|<1$).

| Frecuencia (Hz) | Error anterior (dB) | Error nuevo A (dB) | Error nuevo C (dB) |
|-----------------|--------------------|--------------------|--------------------|
| 4000 | −0,01 | −0,011 | −0,016 |
| 8000 | −0,12 | −0,021 | −0,020 |
| 10000 | −0,26 | −0,011 | −0,009 |
| 12500 | −0,53 | +0,007 | +0,010 |
| 16000 | −1,11 | +0,028 | +0,030 |
| 20000 | −2,10 | +0,029 | +0,029 |

(96 kHz, respecto a la respuesta analítica; error máximo en toda la rejilla de 10 Hz a 20 kHz: 0,032 dB en A y 0,033 dB en C.) Por encima de 20 kHz la norma no impone máscara; la respuesta queda como máximo 1,9 dB sobre la analítica hasta Nyquist.

**Cotejo con la norma.** Los límites de clase 1 de la Tabla 2 de **IEC 61672-1:2002** se leyeron del texto de IS 15575 (Part 1):2005, adopción idéntica (lectura con OCR; solo se usaron las filas legibles, en `tests/test_weighting_iec.py`). Resultado: **el diseño anterior ya cumplía esa máscara** (por ejemplo, −1,11 dB a 16 kHz frente a un límite inferior de −17 dB), de modo que la corrección no era necesaria para pasar esa tabla, pero consumía entre 0,5 y 2 dB del margen de la tolerancia (que debe cubrir también micrófono y caja del instrumento). **La edición 2013 (vigente) no se verificó**: endurece algunos límites de agudos y su texto no estaba disponible. Los valores de la tabla corresponden a las frecuencias exactas de tercio de octava (12,589 Hz, no 12,5 Hz).

---

## 3. Flujo de señal

```mermaid
%%{init: {'theme':'base','themeVariables':{'background':'#ffffff','primaryColor':'#f8fafc','primaryBorderColor':'#1f2937','primaryTextColor':'#111827','lineColor':'#1f2937','fontFamily':'Arial'},'flowchart':{'curve':'step','htmlLabels':false}}}%%
flowchart TD
    A[/"Micrófono / tarjeta de sonido"/] --> B["Callback PortAudio: copia y encola"]
    B --> C["Cola acotada"]
    C --> D["AudioWorker (QThread)"]
    D --> E["Calibración: muestras a Pa"]
    E --> F["Divide el bloque calibrado en dos ramas paralelas"]
    F -- "Sonómetro" --> G["Sobremuestreo x2 (96 kHz)"]
    G --> H["Ponderación A/C/Z (IIR)"]
    H --> I["Detector F/S/I"]
    I --> J["Estadística: Leq, Lmax, Lmin, LN"]
    F -- "Espectro" --> K["Búfer circular (tasa de entrada)"]
    K --> L["Ventana y FFT"]
    L --> M["Escalado: amplitud, RMS, potencia o PSD"]
    M --> N["Compensación de micrófono y ponderación"]
    N --> O["Promediado y retención de picos"]
    J --> P["Señales Qt"]
    O --> P
    P --> Q[/"UI: medidores, espectro, espectrograma"/]
```

Las dos ramas se alimentan del mismo bloque calibrado, pero **cada una trabaja a su tasa**: el sonómetro a 96 kHz (para cumplir IEC 61672) y el espectro a la tasa de entrada.

```mermaid
%%{init: {'theme':'base','themeVariables':{'background':'#ffffff','primaryColor':'#f8fafc','primaryBorderColor':'#1f2937','primaryTextColor':'#111827','lineColor':'#1f2937','fontFamily':'Arial'},'flowchart':{'curve':'step','htmlLabels':false}}}%%
flowchart TD
    A["Espectro de potencia P_k del cuadro actual"] --> B{"¿Modo de promediado?"}
    B -- "Lineal (N bloques)" --> C["Media móvil de N cuadros"]
    B -- "Exponencial (F / S)" --> D["S = alfa P + (1 - alfa) S anterior"]
    B -- "Infinito" --> E["Media corrida: S + (P - S) / n"]
    C --> F["Espectro promediado"]
    D --> F
    E --> F
    A --> G{"¿Retención de picos activa?"}
    G -- "Sí" --> H["Pico = máx(P, pico anterior con caída)"]
    G -- "No" --> I["Sin traza de picos"]
    F --> J[/"Vista de espectro"/]
    H --> J
```

Arquitectura por capas (MVC), con la dirección de las dependencias:

```mermaid
%%{init: {'theme':'base','themeVariables':{'background':'#ffffff','primaryColor':'#f8fafc','primaryBorderColor':'#1f2937','primaryTextColor':'#111827','lineColor':'#1f2937','fontFamily':'Arial'},'flowchart':{'curve':'step','htmlLabels':false}}}%%
flowchart LR
    V["Vista: ui/ (PySide6, pyqtgraph)"] --> C["Controlador: controllers/"]
    C --> M["Modelo: core/ (numpy, scipy)"]
    C --> W["Adquisición: audio/ (sounddevice)"]
    W --> C
    C --> V
```

`core/` no importa Qt ni sounddevice, de modo que todo el cálculo se prueba sin interfaz ni hardware.

---

## 4. Matemática de la FFT

### 4.1 Definiciones

Para un cuadro de $N$ muestras $x[n]$ (en Pa), ventana $w[n]$ y frecuencia de muestreo $f_s$:

$$X[k] = \sum_{n=0}^{N-1} w[n]\,x[n]\,e^{-j2\pi kn/N}, \qquad f_k = k\,\Delta f, \qquad \Delta f = \frac{f_s}{N}$$

Hay $N/2$ líneas útiles. La duración del cuadro es $T = N/f_s$. Con $f_s = 48\ \mathrm{kHz}$:

| $N$ | 2048 | 4096 | 8192 | 16384 | 32768 |
|-----|------|------|------|-------|-------|
| $\Delta f$ (Hz) | 23,44 | 11,72 | 5,86 | 2,93 | 1,46 |
| $T$ (ms) | 42,7 | 85,3 | 170,7 | 341,3 | 682,7 |

Constantes de la ventana (sumas sobre $n$):

$$\mathrm{CG} = \frac{1}{N}\sum w[n], \qquad \mathrm{ENBW}_{\text{bins}} = \frac{N\sum w^2[n]}{\left(\sum w[n]\right)^2}, \qquad \mathrm{ENBW}_{\text{Hz}} = \mathrm{ENBW}_{\text{bins}}\,\Delta f$$

### 4.2 Escalas de salida (unilaterales)

| Escala | Fórmula (líneas $k \neq 0,\ N/2$) | Unidad | Uso |
|--------|-----------------------------------|--------|-----|
| Amplitud (pico) | $A_k = \dfrac{2\,\lvert X[k]\rvert}{\sum w}$ | Pa | Tonos |
| RMS | $A_k/\sqrt{2}$ | Pa | Tonos, nivel en dB SPL |
| Espectro de potencia | $P_k = \dfrac{2\,\lvert X[k]\rvert^2}{\left(\sum w\right)^2}$ | Pa² | Tonos |
| Densidad espectral (PSD) | $S_k = \dfrac{2\,\lvert X[k]\rvert^2}{f_s\sum w^2}$ | Pa²/Hz | **Ruido** |

Las líneas $k=0$ y $k=N/2$ no se duplican. La relación entre potencia y densidad es

$$S_k = \frac{P_k}{\mathrm{ENBW}_{\text{Hz}}}$$

Nivel por línea: $L_k = 10\log_{10}\!\left(P_k/p_0^2\right)$ con $p_0 = 20\ \mu\mathrm{Pa}$. SpectraPLUS ofrece la PSD en unidades²/Hz o unidades/√Hz (cap. 8, *Power Spectral Density*); aquí se admiten ambas, siendo la segunda $\sqrt{S_k}$.

### 4.3 Verificación numérica (resultados reales)

**Amplitud de un tono de 1 Pa de pico** (N = 8192, $f_s$ = 96 kHz), en el centro de un bin y a medio bin:

| Ventana | Centro (dB) | Medio bin (dB) |
|---------|-------------|----------------|
| Rectangular | 0,000 | −3,921 |
| Hann | 0,000 | −1,424 |
| Blackman-Harris | 0,000 | −0,826 |
| Flat-top | 0,000 | −0,010 |
| Kaiser (β = 14) | 0,000 | −0,713 |

**PSD de ruido blanco** (varianza 1 Pa², Hann, 50 % de solape, promediado): medida $2{,}082\times10^{-5}$ Pa²/Hz frente a $2{,}083\times10^{-5}$ teórica, es decir, $\sigma^2/(f_s/2)$.

**Potencia total (Parseval).** La suma de $P_k$ **no** da la media cuadrática: la sobreestima en el factor ENBW, porque la potencia de un tono se reparte en varias líneas. La forma correcta es

$$\overline{p^2} = \sum_k S_k\,\Delta f = \frac{1}{\mathrm{ENBW}_{\text{bins}}}\sum_k P_k$$

Prueba con una señal de media cuadrática 1,084 Pa² y Hann (ENBW = 1,5): $\sum P_k = 1{,}625$ (error de +1,76 dB); $\sum P_k/\mathrm{ENBW} = 1{,}0834$ y $\sum S_k\Delta f = 1{,}0834$ (coinciden con la referencia salvo el error de estimación del propio cuadro). Este es el cálculo que usará el medidor de potencia total y las bandas derivadas de la FFT.

### 4.4 Ponderación y compensación en el dominio de la frecuencia

$$L_k^{\,\text{pond}} = L_k + W_X(f_k) - C_{\text{mic}}(f_k)$$

con $W_X$ la respuesta analítica A, C o Z (dB) y $C_{\text{mic}}$ el offset del micrófono, que se **resta** (convención de SpectraPLUS). El nivel total ponderado se obtiene sumando en potencia, nunca en dB:

$$L_{\text{total}} = 10\log_{10}\!\left(\frac{1}{p_0^2\,\mathrm{ENBW}_{\text{bins}}}\sum_k P_k\,10^{\,(W_X(f_k)-C_{\text{mic}}(f_k))/10}\right)$$

**Advertencia verificada (paso 2.1).** Cuando la ponderación varía con fuerza dentro del lóbulo principal de la ventana, el *máximo* de la FFT deja de ser el nivel del tono. A 100 Hz con N = 8192 y $f_s$ = 48 kHz, la curva A sube 0,82 dB por línea; con Flat-top el máximo se desplaza a una línea vecina y lee **+0,51 dB** de más. La suma de potencia de la ecuación anterior da +0,07 dB a 100 Hz y ≤ 0,01 dB desde 250 Hz. Regla de la interfaz: el nivel ponderado se muestra con la potencia total; el cursor sobre la traza muestra el valor de la línea, rotulado como tal.

### 4.5 Bandas fraccionarias desde la FFT (vista rápida)

Para una banda $[f_1, f_2)$ se integra la PSD, con peso fraccionario en las líneas de borde:

$$\overline{p^2}_{\text{banda}} = \sum_{k:\ f_1 \le f_k < f_2} S_k\,\Delta f$$

Una banda solo es válida si contiene al menos 3 líneas; con menos se oculta en vez de mostrar un valor poco fiable.

**Implementado** en `fractional_octave_from_fft` (v0.6). Esta vista es orientativa: el banco IEC 61260 queda unos **+0,19 dB** por encima de las bandas integradas de la FFT, porque un Butterworth de orden $N$ con −3 dB en los bordes tiene un ancho de banda de ruido mayor que la banda ideal:

$$\frac{B_{\text{ruido}}}{f_2-f_1}=\frac{\pi/2N}{\sin(\pi/2N)}\;\xrightarrow{N=3}\;1{,}047\;\Rightarrow\;+0{,}20\ \text{dB}$$

---

## 5. Promediado y retención de picos

**Regla:** se promedia siempre en el dominio de la **potencia** ($P_k$ o $S_k$), nunca en dB.

| Modo | Fórmula | Parámetro |
|------|---------|-----------|
| Lineal (N bloques) | $\bar P_n = \dfrac{1}{M}\sum_{j=0}^{M-1} P_{n-j}$ | $M$ cuadros |
| Exponencial | $\bar P_n = \alpha P_n + (1-\alpha)\bar P_{n-1}$, con $\alpha = 1 - e^{-H/(f_s\tau)}$ | $\tau$: Fast 0,125 s, Slow 1 s |
| Infinito | $\bar P_n = \bar P_{n-1} + \dfrac{P_n - \bar P_{n-1}}{n}$ | reinicio manual |

$H$ es el avance (hop) entre cuadros. SpectraPLUS expresa sus modos SLM como velocidades de caída (Fast 32, Medium 20, Slow 4 dB/s); la constante equivalente es $\tau = 4{,}343/r$ (0,136 s, 0,217 s y 1,086 s), cercana a los 0,125 s y 1 s de la IEC 61672. Se adoptan los valores de la norma.

**Solape.** $H = N(1-r)$ con $r$ la fracción de solape. Recomendación: Hann 50 %, Blackman-Harris y Flat-top 66–75 %. Con $K$ promedios independientes la incertidumbre estadística de una estimación de ruido es aproximadamente

$$\sigma_{\text{dB}} \approx \frac{4{,}34}{\sqrt{K}}$$

(por ejemplo ±1,1 dB con $K = 16$; el solape reduce el $K$ efectivo).

**Forma exacta y verificación (paso 2.2).** Cada línea de la potencia promediada sigue una chi-cuadrado de $2K$ grados de libertad, y su desviación típica en dB es $\sigma_{\text{dB}} = 4{,}343\sqrt{\psi'(K)}$ ($\psi'$ = trigamma), que tiende a $4{,}34/\sqrt{K}$ para $K$ grande. Con $K$ efectivo igual a $M$ (lineal), $(2-\alpha)/\alpha$ (exponencial) o $n$ (infinito). Medido con ruido blanco y Hann sin solape:

| Caso | Medido (dB, 3 semillas) | Teórico (dB) |
|------|-------------------------|--------------|
| Periodograma crudo | 5,52 – 5,87 | 5,57 |
| Lineal, $M = 16$ | 1,04 – 1,18 | 1,10 |
| Exponencial, $\tau$ = 0,125 s, $K_{\text{ef}}$ = 11,7 | 1,23 – 1,34 | 1,29 |

Promediar en dB en vez de en potencia subestima el ruido en **2,49 dB** (teórico 2,51 dB, constante de Euler-Mascheroni); por eso el código solo acepta potencia.

**Costo del modo lineal.** Guarda los $M$ últimos cuadros: con $M$ = 64 y 4097 líneas ocupa 2,2 MB y tarda 11 µs por cuadro, pero con $M$ = 1000 (máximo de SpectraPLUS) y 16385 líneas ocupa unos **135 MB**. Para ventanas largas se recomienda el modo exponencial o el infinito, que solo guardan un espectro.

**Retención de picos** con caída de $r$ dB/s (SpectraPLUS: Fast 32, Medium 20, Slow 4, Forever):

$$\hat P_k \leftarrow \max\!\left(P_k,\ \hat P_k\,10^{-rH/(10 f_s)}\right)$$

El promediado vectorial (síncrono) requiere disparo (*trigger*) para dar resultados con sentido; queda para una fase posterior.

---

## 6. Calibración

### 6.1 Procedimiento

Basado en el cap. 8 de SpectraPLUS (*Calibration*), con dos mejoras de rigor:

1. Aplicar el calibrador (94 dB a 1 kHz, o 114 dB a 250 Hz con pistófono) y no cambiar la ganancia de entrada después.
2. Adquirir 5 s (SpectraPLUS usa 1 s) y medir el RMS **de banda estrecha** alrededor de la frecuencia del calibrador, para rechazar ruido de fondo.
3. Calcular el factor y verificar estabilidad: la desviación entre ventanas de 1 s debe ser menor de 0,05 dB; si no, se rechaza la calibración.
4. Guardar el factor, la fecha y el dispositivo en un archivo de sesión.

$$k_{\text{cal}} = \frac{p_{\text{rms,cal}}}{x_{\text{rms}}}\ \left[\tfrac{\text{Pa}}{\text{FS}}\right], \qquad p_{\text{rms,cal}} = p_0\,10^{L_{\text{cal}}/20}$$

Con la sensibilidad del micrófono $S$ (mV/Pa) y la tensión de plena escala $V_{FS}$ de la entrada:

$$k_{\text{cal}} = \frac{V_{FS}}{S\cdot 10^{-3}}$$

Conversión de nivel digital a SPL, con $K$ constante tras calibrar:

$$L_{\text{SPL}} = L_{\text{dBFS}} + K, \qquad K = L_{\text{cal}} - L_{\text{dBFS,cal}}$$

**Verificación implementada (paso 2.3, `core/calibration.py`).** `measure_calibrator()` registra 5 s o más y devuelve un resultado que se acepta o se rechaza con motivo. Comprobaciones, en este orden:

| Comprobación | Umbral por defecto | Motivo de rechazo |
|--------------|--------------------|-------------------|
| Sobrecarga | alguna muestra con $\lvert x\rvert \ge 0{,}99$ | reducir la ganancia de entrada |
| Frecuencia del pico | dentro de ±3 % de la nominal | no se detecta el tono del calibrador |
| Nivel mínimo | ≥ −60 dBFS | aumentar la ganancia |
| Relación señal/ruido | ≥ 15 dB (tono frente al resto del espectro) | ruido o zumbido excesivo |
| Estabilidad | desviación entre ventanas de 1 s ≤ 0,05 dB respecto a la mediana | falta de estabilidad |

El RMS del tono es de **banda estrecha**: FFT Flat-top, suma de las líneas del lóbulo principal dividida por el ENBW. Un zumbido de 50 Hz 6 dB por debajo del tono inflaría ~1 dB un RMS de banda ancha; el de banda estrecha lo ignora (error < 0,02 dB en la prueba). Barrido de validación con tasas de 44,1, 48 y 96 kHz, calibrador desplazado de 997,1 a 1002,3 Hz y niveles de −10 a −50 dBFS: **error máximo 0,0016 dB** entre las calibraciones aceptadas. El umbral de estabilidad acepta saltos de 0,05 dB y rechaza los de 0,1 dB.

El resultado se guarda en un archivo JSON de sesión (factor, desplazamiento dBFS→SPL, nivel y frecuencia del calibrador, corrección de presión, dispositivo y fecha UTC). Una calibración rechazada no se puede guardar ni convertir en `Calibration`.

### 6.2 Advertencias de la interfaz

- **Cambio de ganancia:** SpectraPLUS advierte que la calibración deja de ser válida si se mueve el control de entrada de la tarjeta, y el sistema operativo no permite leerlo. La interfaz mostrará un aviso permanente y pedirá recalibrar.
- **Sobrecarga:** se marca un cuadro si $\max\lvert x\rvert \ge 0{,}99$ (plena escala) y se cuenta en la barra de estado.
- **Calibrador a gran altitud:** el nivel de un pistófono depende de la presión estática; se incluye un campo de corrección para el valor que indique el certificado del calibrador (a la altitud de Quito esa corrección no es despreciable).
- **Sin calibrar:** los niveles se muestran en dBFS con la etiqueta «sin calibrar», nunca como dB SPL.

---

## 7. Diseño de clases (interfaces)

```python
# core/windows.py
@dataclass(frozen=True)
class WindowSpec:
    name: str
    cg: float            # ganancia coherente
    enbw_bins: float     # ancho de banda equivalente de ruido
    scallop_db: float    # escalopeo a medio bin

def get_window(name: str, n: int) -> tuple[np.ndarray, WindowSpec]: ...

# core/spectrum.py
class SpectrumAnalyzer:
    def __init__(self, fs, n_fft=8192, window="hann", overlap=0.5,
                 scale="rms",            # 'amplitude' | 'rms' | 'power' | 'psd'
                 weighting="Z", mic_comp=None): ...
    def push(self, block: np.ndarray) -> list[np.ndarray]: ...  # espectros listos
    freqs: np.ndarray                                              # f_k

# core/averaging.py
class SpectralAverager:
    def __init__(self, mode="exp", m=8, tau=0.125, hop_s=0.0): ...
    def update(self, power: np.ndarray) -> np.ndarray: ...
    def reset(self) -> None: ...

class PeakHold:
    def __init__(self, rate_db_s: float | None, hop_s: float): ...
    def update(self, power: np.ndarray) -> np.ndarray: ...

# core/calibration.py
class MicCompensation:
    @classmethod
    def from_file(cls, path) -> "MicCompensation": ...   # Hz<TAB>dB, PCHIP en log f
    def offset_db(self, freqs) -> np.ndarray: ...
```

Interfaz (Fase 2): `SpectrumView` (pyqtgraph, eje de frecuencia lineal o logarítmico, dB o lineal, marcadores y cursor), `SpectrogramView` (matriz circular de $n_t \times n_f$ mostrada con `ImageItem`, paleta en dB con niveles fijos, actualización a 20–30 FPS) y `CalibrationDialog` (nivel del calibrador, medición, aceptar o rechazar según la estabilidad).

---

### 7.1 Interfaz de la Fase 2 (v0.7)

| Pieza | Responsabilidad | Prueba posible sin Qt |
|-------|-----------------|-----------------------|
| `SpectrumPipeline` | bloque → Pa → FFT → promedio → picos → `SpectrumFrame` (dB, total por Parseval, sobrecarga) | sí (`tests/test_display.py`) |
| `LogResampler` | líneas de FFT → 512/1024 columnas log; máximo por columna en agudos, interpolación en graves | sí |
| `SpectrogramBuffer` | matriz circular tiempo × frecuencia | sí |
| `peak_frequency` | máximo con parábola sobre dB (error < 0,15 bin con Hann) | sí |
| `log_freq_ticks`, `freq_label` | marcas 20 … 20k | sí |
| `SpectrumView`, `SpectrogramView`, `AnalysisPanel`, `CalibrationDialog`, `MainWindow` | dibujo y señales | **no**: requieren PySide6 |

Decisiones: (1) la retención de picos opera sobre el espectro **promediado** (la traza visible), así la traza de picos nunca queda bajo ella; con la potencia cruda de cada cuadro y caída rápida podía quedar por debajo de un promedio lento. (2) En eje logarítmico el espectro se dibuja remuestreado (máximo por columna), no línea a línea ni con el decimado automático de pyqtgraph, que supone espaciado uniforme y deformaría los graves. (3) Solo se dibuja la pestaña visible; el espectrograma acumula siempre y redibuja como máximo cada 40 ms. (4) Sin calibrar, la barra de estado lo indica y los niveles son relativos a plena escala = 1 Pa. (5) La calibración aceptada se guarda en `~/.acoustic_meter/calibration.json` y se recarga al iniciar, con aviso de recalibrar si cambió la ganancia de entrada.

---

## 8. Plan de pruebas y criterios de aceptación

| # | Prueba | Criterio |
|---|--------|----------|
| 1 | Tono de 94 dB, Flat-top, a frecuencias arbitrarias | Error de amplitud ≤ 0,1 dB |
| 2 | Mismo tono con Hann, a medio bin | Escalopeo ≤ 1,45 dB |
| 3 | Ruido blanco calibrado, PSD promediada | Error ≤ 0,5 dB frente a $\sigma^2/(f_s/2)$ |
| 4 | Parseval: $\sum S_k\Delta f$ frente a media cuadrática temporal | ≤ 0,1 dB |
| 5 | Ruido rosa: nivel total ponderado A por FFT frente a Leq(A) del sonómetro | Diferencia ≤ 0,5 dB (comprueba dos caminos independientes) |
| 6 | Calibración con tono de 94 dB | Error ≤ 0,1 dB |
| 7 | Streaming: resultado igual con distintos tamaños de bloque | Diferencia nula (≤ 1e-9) |
| 5b | Cadena en streaming (remuestreo + IIR + detector) frente a la predicción con su propia respuesta en frecuencia | ≤ 0,01 dB (cumplida) |
| 5c | Banco de octavas menos bandas FFT frente al exceso de ancho de banda de ruido calculado | ±0,12 dB (cumplida) |
| 8 | CPU: FFT 8192 a 48 kHz, 50 % de solape, espectrograma abierto | Menos del 10 % de un núcleo (cálculo medido: **0,15 %** con promedio y picos; el dibujo no está medido) |

### 8.1 Resultados de la validación cruzada (paso 2.4)

(a) Con ruido rosa, FFT y sonómetro difieren ≤ 0,07 dB en Z, C y A. (b) Con ruido blanco hasta Nyquist el sonómetro leía ≈ 0,25 dB menos que la FFT por el corte del remuestreador (0,95 Nyquist) y por la desviación de la ponderación digital en agudos; tras corregir el diseño de las ponderaciones (§2.5) queda −0,04 dB en A y C y ≈ −0,2 dB en Z (solo el remuestreador). En todos los casos coincide con la prevista por las respuestas de los filtros (±0,03 dB), así que no es un error de la cadena en streaming. (c) Las bandas más altas (1/3 de 20 kHz: −0,06 dB; 1/1 de 16 kHz: −0,16 dB) quedan afectadas por el corte del remuestreador. (d) Los tests usan la misma realización de ruido para ambos caminos, por lo que la diferencia no incluye error estadístico de muestreo.

---

## 9. Hoja de ruta de la Fase 2

| Paso | Contenido | Prueba que lo cierra |
|------|-----------|----------------------|
| 2.1 | `windows.py` y `spectrum.py` con las cuatro escalas | #1 a #4 y #7: **cumplidas** (56 tests) |
| 2.2 | `averaging.py` y retención de picos | estadística chi-cuadrado y caída en dB/s: **cumplidas** (74 tests) |
| 2.3 | Calibración y `MicCompensation` | #6: **cumplida** (error ≤ 0,1 dB; 0,0016 dB medido; 99 tests) |
| 2.4 | Validación cruzada FFT frente a sonómetro | #5: **cumplida** (ruido rosa ≤ 0,07 dB frente a ≤ 0,5 dB exigido; 124 tests) |
| 2.5 | `SpectrumView`, `SpectrogramView` y `CalibrationDialog` | #8 (cálculo: **cumplida**, 0,15 % de un núcleo); **pendiente**: ejecución y revisión visual en un equipo con PySide6 (144 tests; las vistas solo se ejercitaron con Qt simulado) |

---

## 10. Limitaciones conocidas y estado de las observaciones de auditoría

Resueltas en v0.8 (auditoría #005):

| Observación | Resolución | Prueba |
|-------------|------------|--------|
| H-011 Memoria de percentiles | `LevelStatistics` usa un histograma de 0,1 dB (−20…160 dB, 1800 contadores, 14 KB constantes) | `test_statistics_hist.py`: error ≤ 0,05 dB frente al percentil exacto de rango más cercano (≤ 0,1 dB frente al interpolado); 8 h simuladas (230 400 niveles) sin crecimiento de memoria |
| H-013 Ponderación A/C en agudos | Diseño con corrección de alabeo (§2.5); error ≤ 0,03 dB hasta 20 kHz; cotejo con la Tabla 2 de IEC 61672-1:2002 | `test_weighting_iec.py` |
| Rechazo del remuestreador | Test endurecido de −60 a −90 dB (medido −100 dB; rechazo ≥ 90 dB de 26 kHz a Nyquist; rizado ≤ 0,001 dB hasta 20 kHz) | `test_audit1.py` |
| Cambio de ponderación reinicia estadísticos | Mensaje en la barra de estado, o confirmación con opción de cancelar si hay ≥ 5 s acumulados | `test_display.py::test_reset_notice_decisions` y arnés de Qt simulado |

Pendientes:

1. **Interfaz sin ejecutar con Qt real (H-012).** PySide6, pyqtgraph y sounddevice no están instalados en el entorno de desarrollo. La UI se comprobó con compilación y con un arnés de Qt simulado (señales, controlador, persistencia de la calibración, avisos); **no** detecta errores de la API real de Qt/pyqtgraph ni problemas visuales. Primera ejecución real: `python run.py`.
2. **Límites de clase 1 de la edición 2013.** Solo se cotejó la edición 2002 (Tabla 2), y solo las filas legibles. Falta la Tabla 3 de IEC 61672-1:2013 completa (34 frecuencias, clase 1 y 2).
3. **Detector Impulse en bucle de Python.** Cuesta 3,9 % de CPU en total; se vectorizará si hace falta.
4. **Hueco con ruido blanco hasta Nyquist.** Con ponderación Z el sonómetro lee ≈ 0,2 dB menos que la FFT por el corte del remuestreador (0,95 Nyquist); con A o C es −0,04 dB.
5. **Tolerancias de la caja completa.** Los límites de la norma se aplican al instrumento completo (micrófono, preamplificador, detectores); aquí solo se verifica el filtro digital.

---

## Fuentes

- *SpectraPLUS 5 Users Guide*, documento del proyecto: cap. 7 (vistas), cap. 8 (ventanas, promediado, retención de picos, solape, escalas, calibración, compensación de micrófono) y cap. 9 (Leq y estadística).
- Normas citadas por nombre: IEC 61672-1, IEC 61260-1. El texto oficial no se consultó.
- Límites de clase 1 (§2.5): IEC 61672-1:2002, Tabla 2, leída de *IS 15575 (Part 1): 2005* (adopción idéntica), https://law.resource.org/pub/in/bis/S04/is.15575.1.2005.pdf; lectura con OCR, solo filas legibles.
- Valores nominales de ponderación C en agudos: NTi Audio, *Frequency weightings for sound level measurements* (IEC 61672:2014), https://www.nti-audio.com/en/support/know-how/frequency-weightings-for-sound-level-measurements.
- No verificado: IEC 61672-1:2013, Tabla 3 (edición vigente, límites más estrictos en agudos).
