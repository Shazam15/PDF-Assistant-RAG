# Análisis de fallos: B-t4-14b-aud-base frente a B-t4-14b-aud (C5, 20 preguntas)

- B-t4-14b-aud-base: `qwen3:14b-q4_K_M`
- B-t4-14b-aud: `qwen3:14b-q4_K_M`

## Resumen

| | B-t4-14b-aud-base | B-t4-14b-aud |
|---|---|---|
| completitud (gold citado) | 0.625 | 0.725 |
| gold en la evidencia entregada | 0.650 | 0.750 |
| abstenciones | 3 | 0 |
| planificación cortada por longitud | 13 | 13 |
| rondas (media) | 1.70 | 1.75 |
| facetas sin cubrir al final (media) | 1.45 | 1.70 |
| auditoría: ninguna faceta cubierta | 3 | 4 |
| … y aun así conserva evidencia y redacta | 0 | 4 |
| sin redacción (evidencia vacía tras la auditoría) | 3 | 0 |
| pasajes entregados (media) | 2.9 | 3.8 |
| documentos distintos (media) | 1.3 | 1.8 |
| afirmaciones podadas (total) | 27 | 27 |
| tokens generados (media) | 1538 | 1756 |

## Tipos de resultado

| Tipo | B-t4-14b-aud-base | B-t4-14b-aud |
|---|---|---|
| ok | 12 | 14 |
| parcial | 1 | 1 |
| abstención: la auditoría descartó toda la evidencia | 3 | 0 |
| gold no entregado | 4 | 5 |

## Planificación cortada y resultado

| | B-t4-14b-aud-base | B-t4-14b-aud |
|---|---|---|
| planificación cortada | 13 preg.: completitud 0.50, 2 abst. | 13 preg.: completitud 0.58, 0 abst. |
| planificación completa | 7 preg.: completitud 0.86, 1 abst. | 7 preg.: completitud 1.00, 0 abst. |

## Por pregunta

comp = completitud; entr = gold en la evidencia entregada; plan = tokens de planificación (✂ = cortada); R = rondas; ev = pasajes; pod = afirmaciones podadas.

| Pregunta | B-t4-14b-aud-base | B-t4-14b-aud |
|---|---|---|
| q005 | ok; comp 1.0, entr 1.0, plan 256✂, R 1, ev 3, pod 0 | ok; comp 1.0, entr 1.0, plan 256✂, R 2, ev 4, pod 0 |
| q006 ◀ | abstención: la auditoría descartó toda la evidencia; comp 0.0, entr 0.0, plan 198, R 2, ev 0, pod 2 | ok; comp 1.0, entr 1.0, plan 198, R 2, ev 4, pod 0 |
| q012 | ok; comp 1.0, entr 1.0, plan 256✂, R 2, ev 2, pod 2 | ok; comp 1.0, entr 1.0, plan 256✂, R 2, ev 2, pod 2 |
| q014 | ok; comp 1.0, entr 1.0, plan 139, R 2, ev 1, pod 0 | ok; comp 1.0, entr 1.0, plan 139, R 2, ev 1, pod 0 |
| q015 | ok; comp 1.0, entr 1.0, plan 256✂, R 1, ev 3, pod 0 | ok; comp 1.0, entr 1.0, plan 256✂, R 1, ev 3, pod 0 |
| q017 | ok; comp 1.0, entr 1.0, plan 141, R 1, ev 2, pod 1 | ok; comp 1.0, entr 1.0, plan 146, R 1, ev 2, pod 1 |
| q020 ◀ | abstención: la auditoría descartó toda la evidencia; comp 0.0, entr 0.0, plan 256✂, R 2, ev 0, pod 2 | gold no entregado; comp 0.0, entr 0.0, plan 256✂, R 2, ev 10, pod 3 |
| q021 | gold no entregado; comp 0.0, entr 0.0, plan 256✂, R 2, ev 2, pod 2 | gold no entregado; comp 0.0, entr 0.0, plan 256✂, R 2, ev 2, pod 2 |
| q026 ◀ | abstención: la auditoría descartó toda la evidencia; comp 0.0, entr 0.0, plan 256✂, R 2, ev 0, pod 2 | ok; comp 1.0, entr 1.0, plan 256✂, R 2, ev 3, pod 2 |
| q027 | ok; comp 1.0, entr 1.0, plan 246, R 2, ev 5, pod 0 | ok; comp 1.0, entr 1.0, plan 246, R 2, ev 5, pod 0 |
| q031 | ok; comp 1.0, entr 1.0, plan 256✂, R 1, ev 5, pod 0 | ok; comp 1.0, entr 1.0, plan 256✂, R 1, ev 5, pod 0 |
| q034 | ok; comp 1.0, entr 1.0, plan 164, R 2, ev 5, pod 3 | ok; comp 1.0, entr 1.0, plan 164, R 2, ev 5, pod 3 |
| q036 | ok; comp 1.0, entr 1.0, plan 256✂, R 1, ev 5, pod 3 | ok; comp 1.0, entr 1.0, plan 256✂, R 1, ev 5, pod 3 |
| q038 | ok; comp 1.0, entr 1.0, plan 197, R 1, ev 3, pod 0 | ok; comp 1.0, entr 1.0, plan 197, R 1, ev 3, pod 0 |
| q039 | gold no entregado; comp 0.0, entr 0.0, plan 256✂, R 2, ev 2, pod 3 | gold no entregado; comp 0.0, entr 0.0, plan 256✂, R 2, ev 2, pod 3 |
| q041 | gold no entregado; comp 0.0, entr 0.0, plan 256✂, R 2, ev 3, pod 2 | gold no entregado; comp 0.0, entr 0.0, plan 256✂, R 2, ev 3, pod 2 |
| q043 | ok; comp 1.0, entr 1.0, plan 256✂, R 2, ev 5, pod 0 | ok; comp 1.0, entr 1.0, plan 256✂, R 2, ev 5, pod 0 |
| q046 | gold no entregado; comp 0.0, entr 0.0, plan 256✂, R 2, ev 4, pod 3 | gold no entregado; comp 0.0, entr 0.0, plan 256✂, R 2, ev 4, pod 3 |
| q047 | ok; comp 1.0, entr 1.0, plan 203, R 2, ev 2, pod 2 | ok; comp 1.0, entr 1.0, plan 203, R 2, ev 2, pod 2 |
| q049 | parcial; comp 0.5, entr 1.0, plan 256✂, R 2, ev 5, pod 0 | parcial; comp 0.5, entr 1.0, plan 256✂, R 2, ev 5, pod 1 |

◀ = el resultado difiere entre los modelos (3 preguntas).

### q006: Según el boletín del MINSA, ¿cuántos casos confirmados de dengue y cuántas defunciones se notificaron en Panamá durante 2019?

Referencia: 974 casos confirmados (86 con signos de alarma, 881 sin signos de alarma y 6 graves) y 3 defunciones.

- **B-t4-14b-aud-base** (abstención: la auditoría descartó toda la evidencia): No se recuperó evidencia documental suficiente para responder de forma verificable. No se completaron los vacíos con conocimiento externo.
- **B-t4-14b-aud** (ok): Según el boletín informativo del Ministerio de Salud de Panamá, durante el año 2019 se notificaron 974 casos confirmados de dengue en el país [D1]. De estos, 86 presentaron signos de alarma, 881 no presentaron signos de alarma, 6 casos fueron clasificados como dengue grave y se registraron 3 defunciones asociadas a la enfermedad [D1].

### q020: ¿Qué margen por efecto rebote se consideró al dimensionar los sistemas fotovoltaicos residenciales y por qué?

Referencia: Un aumento del 15 % del consumo, para evitar subdimensionar el sistema y reducir su efectividad económica y ambiental.

- **B-t4-14b-aud-base** (abstención: la auditoría descartó toda la evidencia): No se recuperó evidencia documental suficiente para responder de forma verificable. No se completaron los vacíos con conocimiento externo.
- **B-t4-14b-aud** (gold no entregado): Al dimensionar los sistemas fotovoltaicos residenciales, se consideró un margen de reducción del consumo energético del 30 al 40% [D1]. Este margen se establece en función de la capacidad de los sistemas fotovoltaicos para disminuir significativamente el consumo eléctrico en los hogares, lo cual se respalda en estudios que analizan las motivaciones para la adopción de esta tecnología [D1].

### q026: ¿Cuándo se inauguró el canal ampliado (nuevo juego de esclusas) según Robles Batista?

Referencia: El 26 de junio de 2016, con problemas de diseño y reclamos económicos de las empresas constructoras.

- **B-t4-14b-aud-base** (abstención: la auditoría descartó toda la evidencia): No se recuperó evidencia documental suficiente para responder de forma verificable. No se completaron los vacíos con conocimiento externo.
- **B-t4-14b-aud** (ok): **Limitación de cobertura:** la evidencia recuperada no permitió respaldar todos los ejes solicitados; se omiten las decisiones sin sustento documental. Los fragmentos analizados abordan aspectos históricos, ambientales y tecnológicos relacionados con la construcción y ampliación del Canal de Panamá, pero no mencionan directamente la fecha de inauguración del nuevo juego de esclusas [D1], [D2], [D3].
