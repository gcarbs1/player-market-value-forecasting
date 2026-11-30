#!/bin/sh
# Copia as figuras de ../viz/, geradas pelos notebooks, para figures/ antes de compilar ou de enviar ao Overleaf.
cd "$(dirname "$0")" && mkdir -p figures && rm -f figures/*.png && cp ../viz/*.png figures/
