"""
aplicacion_educacion.py
=======================
Aplicación Práctica — Álgebra Lineal en la Educación Colombiana
---------------------------------------------------------------
Modelo vectorial para el análisis de desempeño académico
basado en la Prueba Saber 11 (ICFES).

Componentes del vector de desempeño (R³ simplificado):
    v = (Matemáticas, Lectura Crítica, Ciencias Naturales)
    Escala: 0 – 100 puntos.

Operaciones aplicadas:
  • Suma      → Perfil acumulado del grupo
  • Resta     → Brecha estudiante vs. promedio nacional
  • Prod. esc.→ Puntaje ponderado curricular
  • Norma     → Distancia al referente nacional

Autor : Ian Yoel Hernandez Perez
Curso : Álgebra Lineal
Fecha : 2026
Refs  : ICFES (2023); MEN (2022); NumPy Harris et al. (2020)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# 1. DATOS


COMPONENTES = ["Matemáticas", "Lectura Crítica", "Ciencias Naturales"]

# Resultados hipotéticos Prueba Saber 11 (puntajes /100)
estudiantes: dict[str, np.ndarray] = {
    "Ana":    np.array([72.0, 85.0, 68.0]),
    "Luis":   np.array([90.0, 70.0, 88.0]),
    "María":  np.array([65.0, 78.0, 74.0]),
    "Carlos": np.array([80.0, 82.0, 77.0]),
    "Sofía":  np.array([55.0, 91.0, 63.0]),
}

# Promedio nacional ICFES 2023 (valores de referencia aproximados)
promedio_nacional = np.array([55.0, 58.0, 53.0])

# Pesos curriculares: Matemáticas 40 %, Lectura 35 %, Ciencias 25 %
pesos = np.array([0.40, 0.35, 0.25])

COLORES = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]



# 2. OPERACIONES VECTORIALES

def calcular_metricas(est: dict, prom_nac: np.ndarray,
                      w: np.ndarray) -> dict:
    """
    Calcula para cada estudiante:
      - brecha     : diferencia con el promedio nacional (resta)
      - distancia  : norma de la brecha
      - ponderado  : puntaje ponderado (producto escalar con pesos)
    """
    resultados = {}
    for nombre, vec in est.items():
        brecha    = vec - prom_nac          # Resta de vectores
        distancia = float(np.linalg.norm(brecha))   # Norma
        ponderado = float(np.dot(vec, w))           # Producto escalar
        resultados[nombre] = {
            "vector":    vec,
            "brecha":    brecha,
            "distancia": distancia,
            "ponderado": ponderado,
        }
    return resultados


def promedio_grupo(est: dict) -> np.ndarray:
    """Calcula el vector promedio del grupo (suma / n)."""
    mat = np.array(list(est.values()))
    return np.mean(mat, axis=0)



# 3. EJECUCIÓN Y REPORTE EN CONSOLA

prom_grp = promedio_grupo(estudiantes)
metricas = calcular_metricas(estudiantes, promedio_nacional, pesos)

print("=" * 62)
print("  ANÁLISIS VECTORIAL DE DESEMPEÑO — PRUEBA SABER 11")
print("=" * 62)

print("\n Vector promedio del GRUPO")
for comp, val in zip(COMPONENTES, prom_grp):
    print(f"   {comp:<22}: {val:.1f}")

print("\n Promedio NACIONAL de referencia")
for comp, val in zip(COMPONENTES, promedio_nacional):
    print(f"   {comp:<22}: {val:.1f}")

print("\n Brecha GRUPO vs. NACIONAL  (suma/resta de vectores)")
brecha_grp = prom_grp - promedio_nacional
for comp, val in zip(COMPONENTES, brecha_grp):
    signo = "+" if val >= 0 else ""
    print(f"   {comp:<22}: {signo}{val:.1f}")

print("\n Métricas individuales")
print(f"   {'Estudiante':<10} {'Brecha (M, L, C)':>30}"
      f"  {'Distancia':>10}  {'Ponderado':>10}")
print("   " + "-" * 60)
for nombre, m in metricas.items():
    b = m["brecha"]
    print(f"   {nombre:<10} ({b[0]:+.0f}, {b[1]:+.0f}, {b[2]:+.0f})"
          f"{'':>14}  {m['distancia']:>10.2f}  {m['ponderado']:>10.2f}")

# Ranking por puntaje ponderado
ranking = sorted(metricas.items(),
                 key=lambda x: x[1]["ponderado"], reverse=True)
print("\n Ranking por puntaje ponderado")
for pos, (nombre, m) in enumerate(ranking, 1):
    print(f"   {pos}. {nombre:<10} → {m['ponderado']:.2f} pts")



# 4. GRÁFICOS


# 4a. Gráfico de barras agrupadas por componente 
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(COMPONENTES))
n = len(estudiantes)
ancho = 0.13

for i, (nombre, m) in enumerate(metricas.items()):
    offset = (i - n / 2 + 0.5) * ancho
    bars = ax.bar(x + offset, m["vector"], ancho,
                  label=nombre, color=COLORES[i], alpha=0.85)

# Línea de promedio nacional
ax.plot(x, promedio_nacional, "k--o", linewidth=2,
        markersize=6, label="Prom. nacional", zorder=5)

ax.set_xticks(x)
ax.set_xticklabels(COMPONENTES, fontsize=11)
ax.set_ylabel("Puntaje (0–100)", fontsize=11)
ax.set_title("Desempeño por componente — Prueba Saber 11\n"
             "(Comparación con promedio nacional ICFES)", fontsize=12)
ax.set_ylim(0, 110)
ax.legend(fontsize=9, loc="upper right")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("barras_componentes.png", dpi=150, bbox_inches="tight")
plt.show()

# 4b. Gráfico de radar (perfil vectorial)
N = len(COMPONENTES)
angulos = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angulos += angulos[:1]

fig2, ax2 = plt.subplots(figsize=(7, 7),
                         subplot_kw=dict(polar=True))

for i, (nombre, m) in enumerate(metricas.items()):
    vals = m["vector"].tolist() + m["vector"][:1].tolist()
    ax2.plot(angulos, vals, "o-", linewidth=2,
             label=nombre, color=COLORES[i])
    ax2.fill(angulos, vals, alpha=0.08, color=COLORES[i])

# Promedio nacional
vn = promedio_nacional.tolist() + promedio_nacional[:1].tolist()
ax2.plot(angulos, vn, "k--", linewidth=2.5, label="Prom. nacional")

ax2.set_thetagrids(np.degrees(angulos[:-1]), COMPONENTES, fontsize=11)
ax2.set_ylim(0, 100)
ax2.set_title("Perfil Vectorial de Desempeño Académico\n"
              "Prueba Saber 11 — Colombia", size=13, pad=25)
ax2.legend(loc="upper right", bbox_to_anchor=(1.40, 1.15), fontsize=9)
plt.tight_layout()
plt.savefig("perfil_vectorial.png", dpi=150, bbox_inches="tight")
plt.show()

# 4c. Distancia al promedio nacional (brecha total) 
nombres = list(metricas.keys())
distancias = [metricas[n]["distancia"] for n in nombres]

fig3, ax3 = plt.subplots(figsize=(7, 4))
barras = ax3.barh(nombres, distancias, color=COLORES, alpha=0.85)
ax3.set_xlabel("Distancia euclidiana al promedio nacional", fontsize=11)
ax3.set_title("Brecha global estudiante vs. promedio nacional\n"
              "(Norma del vector diferencia)", fontsize=12)
for bar, val in zip(barras, distancias):
    ax3.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
             f"{val:.1f}", va="center", fontsize=10)
ax3.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("distancia_nacional.png", dpi=150, bbox_inches="tight")
plt.show()

# 4d. Ranking ponderado 
nombres_rank = [r[0] for r in ranking]
puntajes_rank = [r[1]["ponderado"] for r in ranking]
colores_rank = [COLORES[list(metricas.keys()).index(n)]
                for n in nombres_rank]

fig4, ax4 = plt.subplots(figsize=(6, 4))
ax4.bar(nombres_rank, puntajes_rank, color=colores_rank, alpha=0.85)
ax4.set_ylabel("Puntaje ponderado", fontsize=11)
ax4.set_title("Ranking — Puntaje Ponderado Curricular\n"
              "(Producto escalar con pesos M:40 %, L:35 %, C:25 %)",
              fontsize=11)
ax4.set_ylim(0, 100)
for xi, (nombre, pts) in enumerate(zip(nombres_rank, puntajes_rank)):
    ax4.text(xi, pts + 0.8, f"{pts:.1f}", ha="center", fontsize=10)
ax4.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("ranking_ponderado.png", dpi=150, bbox_inches="tight")
plt.show()

print("\n Todos los gráficos han sido guardados.")
print("   Archivos generados:")
for f in ["barras_componentes.png", "perfil_vectorial.png",
          "distancia_nacional.png", "ranking_ponderado.png"]:
    print(f"   • {f}")
