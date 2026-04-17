"""
verificacion_vectores.py
========================
Verificación de operaciones con vectores en R³
usando NumPy y Matplotlib.

Operaciones:
  - 5 sumas de vectores
  - 5 restas de vectores
  - 5 multiplicaciones escalares

Autor : Ian Yoel Hernandez Perez
Curso : Álgebra Lineal
Fecha : 2026
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# UTILIDADES DE IMPRESIÓN


def seccion(titulo: str) -> None:
    """Imprime un encabezado de sección en consola."""
    linea = "=" * 55
    print(f"\n{linea}")
    print(f"  {titulo}")
    print(linea)


def verificar(etiqueta: str, obtenido: np.ndarray, esperado: np.ndarray) -> None:
    """Imprime el resultado y confirma si coincide con el valor esperado."""
    ok = np.allclose(obtenido, esperado)
    estado = "✔  CORRECTO" if ok else "✘  INCORRECTO"
    print(f"  {etiqueta}")
    print(f"    Obtenido : {obtenido}")
    print(f"    Esperado : {esperado}")
    print(f"    Estado   : {estado}\n")



# DATOS DE LOS EJERCICIOS


# SUMA
SUMA = [
    ("S1: A=(2,1,3)  + B=(4,-2,5)",
     np.array([2, 1, 3]),   np.array([4, -2, 5]),  np.array([6, -1, 8])),

    ("S2: C=(-3,2,6) + D=(1,0,-4)",
     np.array([-3, 2, 6]),  np.array([1, 0, -4]),  np.array([-2, 2, 2])),

    ("S3: E=(5,-2,3) + F=(-2,4,1)",
     np.array([5, -2, 3]),  np.array([-2, 4, 1]),  np.array([3, 2, 4])),

    ("S4: G=(0,7,-1) + H=(3,-1,2)",
     np.array([0, 7, -1]),  np.array([3, -1, 2]),  np.array([3, 2, 1])),

    ("S5: I=(6,1,-3) + J=(-4,2,5)",
     np.array([6, 1, -3]),  np.array([-4, 2, 5]),  np.array([2, 3, 2])),
]

# RESTA
RESTA = [
    ("R1: A=(7,3,2)   - B=(2,1,-1)",
     np.array([7, 3, 2]),   np.array([2, 1, -1]),  np.array([5, 2, 3])),

    ("R2: C=(4,-2,5)  - D=(1,3,2)",
     np.array([4, -2, 5]),  np.array([1, 3, 2]),   np.array([3, -5, 3])),

    ("R3: E=(-3,6,1)  - F=(-1,2,4)",
     np.array([-3, 6, 1]),  np.array([-1, 2, 4]),  np.array([-2, 4, -3])),

    ("R4: G=(0,5,-2)  - H=(3,-1,1)",
     np.array([0, 5, -2]),  np.array([3, -1, 1]),  np.array([-3, 6, -3])),

    ("R5: I=(8,-4,3)  - J=(2,2,-5)",
     np.array([8, -4, 3]),  np.array([2, 2, -5]),  np.array([6, -6, 8])),
]

# MULTIPLICACIÓN ESCALAR
ESCALAR = [
    ("M1: k=2,  A=(0,1,2)",   2,  np.array([0, 1,  2]),  np.array([0, 2,  4])),
    ("M2: k=-1, B=(1,2,-1)", -1,  np.array([1, 2, -1]),  np.array([-1, -2, 1])),
    ("M3: k=0,  C=(2,3,1)",   0,  np.array([2, 3,  1]),  np.array([0, 0,  0])),
    ("M4: k=-2, D=(-1,2,0)", -2,  np.array([-1, 2, 0]),  np.array([2, -4, 0])),
    ("M5: k=3,  E=(0,1,-1)",  3,  np.array([0, 1, -1]),  np.array([0, 3, -3])),
]


# VERIFICACIONES NUMÉRICAS


seccion("SUMA DE VECTORES")
for etiq, u, v, esp in SUMA:
    verificar(etiq, u + v, esp)

seccion("RESTA DE VECTORES")
for etiq, u, v, esp in RESTA:
    verificar(etiq, u - v, esp)

seccion("MULTIPLICACIÓN ESCALAR")
for etiq, k, v, esp in ESCALAR:
    verificar(etiq, k * v, esp)


# VISUALIZACIÓN 3D — Suma de vectores (primer ejercicio)


def graficar_suma_3d(u: np.ndarray, v: np.ndarray, titulo: str) -> None:
    """Grafica la suma de dos vectores en R³ usando la regla del triángulo."""
    suma = u + v
    origen = np.zeros(3)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Vector u (azul)
    ax.quiver(*origen, *u, color="royalblue", linewidth=2.5,
              arrow_length_ratio=0.15, label=f"u = {u}")
    # Vector v desde la punta de u (verde)
    ax.quiver(*u, *v, color="seagreen", linewidth=2.5,
              arrow_length_ratio=0.15, label=f"v = {v}")
    # Vector suma (rojo)
    ax.quiver(*origen, *suma, color="crimson", linewidth=2.5,
              arrow_length_ratio=0.15, label=f"u+v = {suma}")

    lim = max(abs(np.concatenate([u, v, suma]))) + 1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title(titulo, fontsize=12)
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    fname = "grafico_suma_S1.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Gráfico guardado: {fname}")


def graficar_todos(operacion: str, datos: list) -> None:
    """
    Resumen en tabla de todos los ejercicios de una operación.
    operacion : 'SUMA', 'RESTA' o 'ESCALAR'
    """
    n = len(datos)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4),
                             subplot_kw={"projection": "3d"})
    if n == 1:
        axes = [axes]

    colores_v1 = "royalblue"
    colores_v2 = "seagreen"
    colores_res = "crimson"
    origen = np.zeros(3)

    for ax, item in zip(axes, datos):
        if operacion == "ESCALAR":
            etiq, k, v, esp = item
            res = k * v
            ax.quiver(*origen, *v, color=colores_v1, linewidth=2,
                      arrow_length_ratio=0.15)
            ax.quiver(*origen, *res, color=colores_res, linewidth=2,
                      arrow_length_ratio=0.15)
            ax.set_title(f"k={k}", fontsize=9)
        else:  # SUMA o RESTA
            etiq, u, v, esp = item
            res = u + v if operacion == "SUMA" else u - v
            ax.quiver(*origen, *u, color=colores_v1, linewidth=2,
                      arrow_length_ratio=0.15)
            ax.quiver(*origen, *v, color=colores_v2, linewidth=2,
                      arrow_length_ratio=0.15)
            ax.quiver(*origen, *res, color=colores_res, linewidth=2,
                      arrow_length_ratio=0.15)
            ax.set_title(etiq.split(":")[0], fontsize=9)

        lim = 10
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
        ax.set_xlabel("x", fontsize=7)
        ax.set_ylabel("y", fontsize=7)
        ax.set_zlabel("z", fontsize=7)
        ax.tick_params(labelsize=6)

    fig.suptitle(f"Visualización 3D — {operacion}", fontsize=13, y=1.01)
    plt.tight_layout()
    fname = f"grafico_{operacion.lower()}_todos.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"  Gráfico guardado: {fname}")


# Gráfico detallado del ejercicio S1
_, u_s1, v_s1, _ = SUMA[0]
graficar_suma_3d(u_s1, v_s1, "S1: Suma de vectores A=(2,1,3) + B=(4,-2,5)")

# Gráficos resumen de todos los ejercicios
seccion("GENERANDO GRÁFICOS")
graficar_todos("SUMA",    SUMA)
graficar_todos("RESTA",   RESTA)
graficar_todos("ESCALAR", ESCALAR)

print("\n¡Verificación completa! Todos los archivos han sido generados.\n")
