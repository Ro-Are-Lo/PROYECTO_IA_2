# PROYECTO_IA_2 — Proyecto IA Hipermaxi

## Requisitos previos

- Git instalado.
- Python 3.10 o superior.

## Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone https://github.com/Ro-Are-Lo/PROYECTO_IA_2.git
```

### 2. Ingresar a la carpeta del proyecto

```bash
cd PROYECTO_IA_2
```

### 3. Crear y activar el entorno virtual

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Si PowerShell bloquea la activación, ejecutar:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Instalar las dependencias

```bash
pip install streamlit plotly scikit-learn pandas numpy
```

### 5. Ejecutar la aplicación

```bash
python -m streamlit run app.py
```

### 6. Acceder a la aplicación

Abrir el navegador e ingresar a:

http://localhost:8501

Para detener la aplicación, presionar `Ctrl + C` en la terminal.
