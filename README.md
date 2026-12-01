# PROYECTO_IA_2 — Proyecto IA Hipermaxi

## Requisitos previos

- Git instalado.
- Python 3.10 o superior.
- WinRAR, 7-Zip o cualquier programa compatible con archivos `.rar`.

## Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone https://github.com/Ro-Are-Lo/PROYECTO_IA_2.git
```

### 2. Ingresar a la carpeta del proyecto

```bash
cd PROYECTO_IA_2
```

### 3. Descomprimir el conjunto de datos

Descomprimir el archivo `DATASET.rar` directamente en la carpeta raíz del proyecto (`PROYECTO_IA_2`).

Los archivos CSV deben quedar en la misma ubicación que `app.py`, no dentro de una subcarpeta.

La estructura debe quedar de la siguiente manera:

```text
PROYECTO_IA_2/
├── app.py
├── DATASET.rar
├── catalog.csv
├── price_history.csv
├── sales.csv
└── ...
```

Este paso es obligatorio para el correcto funcionamiento de la aplicación.

### 4. Crear y activar el entorno virtual

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Si PowerShell bloquea la activación, ejecutar:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Después, volver a ejecutar el comando de activación.

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 5. Instalar las dependencias

```bash
pip install streamlit plotly scikit-learn pandas numpy
```

### 6. Ejecutar la aplicación

```bash
python -m streamlit run app.py
```

### 7. Acceder a la aplicación

Abrir el navegador e ingresar a:

http://localhost:8501

Para detener la aplicación, presionar `Ctrl + C` en la terminal.
