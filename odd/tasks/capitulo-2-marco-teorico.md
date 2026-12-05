# Capítulo 2 — Marco Teórico y Estado del Arte

## Objetivo

Migrar el contenido del entregable de curso (`Capítulo_II.pdf`, provisto como LaTeX por el autor)
a la plantilla de la tesis en `tesis/capitulos/02_marco_teorico.tex`, sin reescribir la redacción
del autor y sin contenido de detección de anomalías.

## Problema

El capítulo 2 de la tesis es un esqueleto de 60 líneas con secciones vacías que coincide ~95% con
el índice del PDF. La integración requiere resolver incompatibilidades de bibliografía, figuras y
entornos LaTeX que el PDF de curso no tiene.

## Decisiones del autor (vinculantes)

- D1. El capítulo queda **fusionado**: Marco Teórico + Estado del Arte en un solo capítulo.
- D2. `Tesis_akatzin/` NO es precedente de formato; solo se usó como referencia del esqueleto.
- D3. El nombre correcto es **Predictor Gamma** (no "Clasificador Gamma"). Su sección queda
  **vacía** porque aún no está implementado.
- D4. Pruebas estadísticas: **solo Friedman y Nemenyi**. Se eliminan Wilcoxon y Bonferroni.
- D5. **Nada** de detección de anomalías: fuera tipos, enfoques, dificultades, Isolation Forest y
  las métricas de detección.
- D6. **No modificar la redacción del autor**: copiar y pegar su texto. Excepciones mínimas
  justificadas: (a) `\section{Capítulo II.}` → `\chapter{...}`; (b) claves de cita alineadas al
  `.bib`; (c) la frase que promete detección de anomalías; (d) `Clasificador` → `Predictor Gamma`.
- D7. Las tres figuras (`correctivo`, `preventivo`, `predictivo`) se dejan **indicadas como
  comentario** con la ruta esperada; el autor las colocará después.
- D8. Secciones `Predictor Gamma` y `Estado del arte` quedan vacías con nota.
- D9. En la explicación teórica de las transformaciones el autor solo pide **un punto de partida**;
  él lo complementa. Marcar con `% TODO` dónde continuar.
- D10. **Corrección ortográfica autorizada explícitamente por el autor**: se corrigen faltas de
  tecleo, tildes y separación de palabras, pero **no se cambia ninguna palabra ni el sentido**.
  Excepción de criterio: palabras ilegibles se reconstruyeron por contexto (`equiquedado` →
  `etiquetado`, `comprar` → `comparar`, `parbol` → `árbol`, `tperminode` → `término de`).

## Alcance

Autorizado: `tesis/capitulos/02_marco_teorico.tex`, `tesis/config/comandos.tex`,
`tesis/referencias/bibliografia.bib`.

No autorizado: renumeración de capítulos, `tesis/main.tex`, capítulo 3, contenido de Gamma.

## Tareas

- [x] T1 — Reescribir `02_marco_teorico.tex` con el contenido del autor, sin detección de anomalías.
- [x] T2 — Convertir `thebibliography` a entradas `.bib`: 4 claves reutilizadas, 4 nuevas.
- [x] T3 — *(no requerida)* El entorno `definicion` no se usa mientras `Predictor Gamma` esté vacío.
      Cuando se implemente, requiere `\newenvironment{definicion}` y el paquete `algorithms`
      (`sudo apt install texlive-science`).
- [x] T4 — Dejar figuras indicadas como comentario con la ruta esperada.
- [x] T5 — Redactar un punto de partida (3 párrafos) sobre la teoría de las transformaciones.
- [x] T6 — Verificar compilación con `latexmk` sin errores.
- [x] T7 — Pasada ortográfica: 141 correcciones de tecleo/tildes sin alterar la redacción (D10).

## Evidencia de verificación

- Ruta elegida: **inline** (un solo archivo sustantivo; el texto fuente ya estaba en el contexto del
  orquestador y la fidelidad literal era el requisito crítico).
- `latexmk -pdf main.tex` → exit 0, 34 páginas, 0 errores, 0 citas indefinidas, 0 referencias rotas.
- Claves citadas: `breiman2001`, `campbell2001`, `chen2016`, `hochreiter1997`, `iso14224`,
  `saxena2008`, `saxena2010`, `si2011`. Todas con entrada en `bibliografia.bib`.
- Corrección forzada: el carácter `ṕ` (U+1E55) en `desemṕeño` y `reṕlica` rompía la compilación con
  pdflatex; se sustituyó por `p`. No es criterio de estilo, es requisito técnico.
- Pasada ortográfica (T7): 137 reemplazos en 107 formas distintas + 4 residuales = **141**. Patrones
  dominantes: plurales mal acentuados (`-ciónes` → `-ciones`, 37 casos), tildes omitidas
  (`tambien`, `metodo`, `numero`, `mas` → `más`), palabras partidas (`de be`, `par areducir`,
  `a la fallase`). Verificación: extracción de las 451 palabras únicas del capítulo revisada a mano.
- Rebuild limpio tras la pasada: `latexmk -C && latexmk -pdf` → exit 0, 34 páginas, 0 errores,
  0 citas indefinidas, 0 referencias rotas.
- Aviso de entorno: `main.aux` puede corromperse por compilaciones concurrentes del editor
  (`LaTeX Error: Missing \begin{document}` con una línea `\abx@aux@defaultrefcontext` truncada).
  Solución: esperar a que no haya `pdflatex`/`latexmk` y hacer `latexmk -C`.
- `Clasificador Gamma` → `Predictor Gamma` en las tres menciones (instrucción D3).
- Pendiente del autor: colocar las 3 imágenes en `tesis/figuras/arquitectura/` y descomentar.
- Pendiente del autor: `Estado del arte` y `Predictor Gamma` vacíos por decisión.


## Criterios de aceptación

- `latexmk -pdf main.tex` termina con exit 0 y cero `^!` en el log.
- Cero `\cite` sin entrada en el `.bib` y cero entradas del `.bib` que el capítulo cite mal.
- El texto del autor permanece literal (incluidos sus errores de tecleo, por instrucción D6).
- No aparece "detección de anomalías", "Isolation Forest", "Wilcoxon" ni "Bonferroni".

## Verificación

`cd tesis && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`
