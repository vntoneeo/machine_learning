"""
=============================================================
  PASO PREVIO AL OUTLIER DETECTION:
  ANÁLISIS DE DISTRIBUCIONES
=============================================================
PREGUNTA CLAVE:
  ¿Mis datos son normales? ¿Están sesgados? ¿Tienen colas pesadas?
  → La respuesta determina qué método de outlier usar.
 
MAPA DE DECISIÓN:
  Distribución normal     → Z-score estándar (|z| > 3)
  Normal pero pequeña n   → Z-score modificado (MAD) con |z| > 3.5
  Asimétrica (skewed)     → IQR con ajuste, o transformar primero
  Multimodal / rara       → Isolation Forest o DBSCAN
=============================================================
"""
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings
warnings.filterwarnings("ignore")
 
OUTPUT = "/sessions/compassionate-eager-babbage/mnt/outputs/"
np.random.seed(42)
 
# ── Datos limpios del script anterior ──────────────────────────
raw_data = [{"id_cliente":1001,"edad":35,"genero":"F","ingresos_mensuales":45000,
             "uso_datos_GB":3.4,"llamadas_prom_dia":5,"tipo_plan":"Básico",
             "soporte_llamado_ult30dias":1,"meses_contrato":12,"churn":0}]
for i in range(1002, 1101):
    raw_data.append({
        "id_cliente": i,
        "edad":               np.random.choice([np.random.randint(18, 80), 200, -10, None]),
        "genero":             np.random.choice(["M","F","Masculino","Fem",None]),
        "ingresos_mensuales": np.random.choice([np.random.randint(15000,80000),10,500000,None]),
        "uso_datos_GB":       np.random.choice([np.random.uniform(0,30),500.0,None]),
        "llamadas_prom_dia":  np.random.choice([np.random.randint(0,20),None]),
        "tipo_plan":          np.random.choice(["Básico","Estándar","Premium","basico","PREMIUM",None]),
        "soporte_llamado_ult30dias": np.random.choice([np.random.randint(0,10),None]),
        "meses_contrato":     np.random.choice([np.random.randint(1,60),None]),
        "churn":              np.random.choice([0,1,None]),
    })
 
df_raw = pd.DataFrame(raw_data)
 
# Limpieza mínima para poder analizar distribuciones
df = df_raw.dropna(subset=["churn"]).copy()
df["churn"] = df["churn"].astype(int)
 
MAPA_GENERO = {"M":"M","F":"F","Masculino":"M","Fem":"F"}
MAPA_PLAN   = {"Básico":"Básico","basico":"Básico","Estándar":"Estándar",
               "Premium":"Premium","PREMIUM":"Premium"}
df["genero"]    = df["genero"].map(MAPA_GENERO)
df["tipo_plan"] = df["tipo_plan"].map(MAPA_PLAN)
 
for col in ["edad","ingresos_mensuales","uso_datos_GB","llamadas_prom_dia",
            "soporte_llamado_ult30dias","meses_contrato"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
 
# Eliminar outliers imposibles ANTES de analizar distribuciones
# (para ver la distribución real, no la contaminada por errores de captura)
REGLAS = {
    "edad": (18,100), "ingresos_mensuales": (1000,200000),
    "uso_datos_GB": (0,100), "llamadas_prom_dia": (0,50),
    "soporte_llamado_ult30dias": (0,30), "meses_contrato": (1,360),
}
for col, (lo, hi) in REGLAS.items():
    mask = ~df[col].between(lo, hi) & df[col].notna()
    df.loc[mask, col] = np.nan
 
# Trabajar solo con filas que tienen dato válido en cada columna
COLS_NUM = ["edad","ingresos_mensuales","uso_datos_GB",
            "llamadas_prom_dia","soporte_llamado_ult30dias","meses_contrato"]
 
 
# ══════════════════════════════════════════════════════════════
# PASO A — MÉTRICAS DE FORMA DE LA DISTRIBUCIÓN
# ══════════════════════════════════════════════════════════════
 
print("=" * 70)
print("  ANÁLISIS DE DISTRIBUCIONES")
print("=" * 70)
print("""
MÉTRICAS CLAVE:
  Skewness  (asimetría):
    ≈ 0          → distribución simétrica (bien para Z-score)
    > +1         → cola larga a la DERECHA (muchos valores bajos, pocos altos)
    < -1         → cola larga a la IZQUIERDA
    |skew| > 1   → transformar (log, sqrt) antes de usar Z-score estándar
 
  Kurtosis (curtosis, "peso de las colas"):
    ≈ 3 (normal) → normal → Z-score ok
    > 3 (leptocúrtica) → colas pesadas, más outliers de lo esperado
    < 3 (platicúrtica) → colas ligeras
 
  Test de Shapiro-Wilk:
    H0: los datos siguen distribución normal
    p > 0.05 → no rechazamos normalidad → Z-score estándar es válido
    p ≤ 0.05 → rechazamos normalidad → usar IQR ajustado o Z-score modificado
""")
 
print(f"  {'Variable':<30} {'n válido':>8} {'Skewness':>10} {'Kurtosis':>10} "
      f"{'Shapiro p':>12} {'Distribución':>15}")
print(f"  {'-'*30} {'-'*8} {'-'*10} {'-'*10} {'-'*12} {'-'*15}")
 
resumen = {}
for col in COLS_NUM:
    serie = df[col].dropna()
    n     = len(serie)
    skew  = serie.skew()
    kurt  = serie.kurtosis() + 3   # pandas devuelve exceso; sumamos 3 para kurtosis real
    _, p_shapiro = stats.shapiro(serie) if n >= 3 else (None, None)
 
    # Clasificación de la distribución
    if p_shapiro and p_shapiro > 0.05 and abs(skew) < 0.5:
        tipo = "Normal ✅"
    elif abs(skew) > 1:
        tipo = "Asimétrica ⚠️"
    else:
        tipo = "Casi normal 🔶"
 
    resumen[col] = {
        "n": n, "skew": skew, "kurt": kurt,
        "p_shapiro": p_shapiro, "tipo": tipo
    }
    p_str = f"{p_shapiro:.4f}" if p_shapiro else "n/a"
    print(f"  {col:<30} {n:>8} {skew:>+10.3f} {kurt:>10.3f} {p_str:>12} {tipo:>15}")
 
"""
DECISIÓN: calcular skewness, kurtosis y Shapiro-Wilk PRIMERO
  Qué hice   : Medí numéricamente la forma de cada distribución
               antes de elegir el método de outlier.
  Por qué    : Un |skew| > 1 significa que la media está "jalada"
               hacia la cola, y la SD también se infla. El Z-score
               estándar usaría esa media/SD distorsionada → detectaría
               como outlier puntos que son simplemente parte de la
               cola natural de la distribución.
  Alternativa: Ir directamente a los boxplots visualmente.
               ÚTIL pero subjetivo. Las métricas numéricas son
               reproducibles y aplicables en pipelines automáticos.
  Teoría     : Shapiro-Wilk es el test de normalidad más potente
               para n < 50. Para n > 5000 usar Kolmogorov-Smirnov.
               IMPORTANTE: con n suficientemente grande casi cualquier
               distribución rechaza normalidad por el poder estadístico
               del test, no porque sea prácticamente diferente.
"""
 
 
# ══════════════════════════════════════════════════════════════
# PASO B — VISUALIZACIÓN: HISTOGRAMA + Q-Q PLOT POR VARIABLE
# ══════════════════════════════════════════════════════════════
 
fig, axes = plt.subplots(len(COLS_NUM), 2,
                          figsize=(14, len(COLS_NUM) * 3.2))
fig.suptitle("Análisis de Distribuciones — Histograma + Q-Q Plot",
             fontsize=14, fontweight="bold", y=1.01)
 
for i, col in enumerate(COLS_NUM):
    serie = df[col].dropna()
    info  = resumen[col]
    ax_hist = axes[i, 0]
    ax_qq   = axes[i, 1]
 
    # ── Histograma ──────────────────────────────────────────
    ax_hist.hist(serie, bins="auto", color="#4C72B0", edgecolor="white",
                 alpha=0.85, density=True)
    # Curva normal de referencia
    x_ref = np.linspace(serie.min(), serie.max(), 200)
    ax_hist.plot(x_ref,
                 stats.norm.pdf(x_ref, serie.mean(), serie.std()),
                 color="#DD8452", linewidth=2, linestyle="--",
                 label="Normal teórica")
    ax_hist.axvline(serie.mean(),   color="red",   lw=1.2, ls=":", label=f"Media={serie.mean():.1f}")
    ax_hist.axvline(serie.median(), color="green", lw=1.2, ls=":", label=f"Mediana={serie.median():.1f}")
    ax_hist.set_title(f"{col}\nskew={info['skew']:+.2f}  kurt={info['kurt']:.2f}  "
                       f"Shapiro p={info['p_shapiro']:.3f}  →  {info['tipo']}",
                      fontsize=9, fontweight="bold")
    ax_hist.legend(fontsize=7.5)
    ax_hist.set_ylabel("Densidad")
 
    """
    DECISIÓN: superponer curva normal de referencia al histograma
      Qué hice   : Dibujé la curva normal teórica (misma media/SD
                   que los datos) encima del histograma.
      Por qué    : Si las barras se alejan mucho de la curva naranja,
                   visualmente confirmas que los datos NO son normales.
                   La distancia entre la línea roja (media) y verde
                   (mediana) es una segunda señal de asimetría:
                   si coinciden → simétrico; si se separan → asimétrico.
      Alternativa: Solo el histograma. Menos informativo porque no
                   tienes referencia de cómo debería verse si fuera normal.
      Teoría     : Cuando skew > 0 (cola derecha), la media > mediana
                   porque los valores altos "jalan" la media.
                   Ejemplo clásico: salarios — la mayoría gana poco,
                   unos pocos ganan mucho → distribución sesgada a derecha.
    """
 
    # ── Q-Q Plot ─────────────────────────────────────────────
    (osm, osr), (slope, intercept, r) = stats.probplot(serie, dist="norm")
    ax_qq.scatter(osm, osr, color="#4C72B0", s=25, alpha=0.7, label="Datos reales")
    qq_line = np.array([min(osm), max(osm)])
    ax_qq.plot(qq_line, slope * qq_line + intercept,
               color="#DD8452", lw=2, label=f"Línea teórica (r={r:.3f})")
    ax_qq.set_xlabel("Cuantiles teóricos (Normal)")
    ax_qq.set_ylabel("Cuantiles observados")
    ax_qq.set_title(f"Q-Q Plot — {col}", fontsize=9, fontweight="bold")
    ax_qq.legend(fontsize=7.5)
 
    """
    DECISIÓN: Q-Q Plot (Quantile-Quantile)
      Qué hice   : Grafiqué los cuantiles de los datos reales contra
                   los cuantiles de una distribución normal teórica.
      Por qué    : Si los puntos siguen la línea roja → normal.
                   Si se curvan en los extremos → colas pesadas (outliers).
                   Si se doblan en el medio → distribución bimodal.
                   Es MÁS sensible que el histograma para detectar
                   desviaciones de normalidad en los extremos.
      Alternativa: P-P plot (Probability-Probability).
                   Más sensible en el centro de la distribución,
                   menos sensible en los extremos. Menos útil para
                   detectar outliers. Descartado aquí.
      Teoría     : El coeficiente r del Q-Q plot es la correlación
                   entre los cuantiles. r ≈ 1 → normalidad.
                   r < 0.99 (con n pequeño) es señal de advertencia.
    """
 
plt.tight_layout()
plt.savefig(OUTPUT + "fig_distribuciones.png", dpi=150,
            bbox_inches="tight", facecolor="white")
plt.close()
print(f"\n  ✅ fig_distribuciones.png guardado")
 
 
# ══════════════════════════════════════════════════════════════
# PASO C — DECISIÓN: QUÉ MÉTODO DE OUTLIER USAR POR VARIABLE
# ══════════════════════════════════════════════════════════════
 
print("\n" + "=" * 70)
print("  ÁRBOL DE DECISIÓN: MÉTODO DE OUTLIER POR VARIABLE")
print("=" * 70)
 
def elegir_metodo_outlier(skew, kurt, p_shapiro, n):
    """
    Árbol de decisión para elegir el método de detección de outliers.
    """
    if n < 30:
        return "Z-score modificado (MAD)", "n muy pequeño → medidas robustas"
    if p_shapiro > 0.05 and abs(skew) < 0.5:
        return "Z-score estándar (|z|>3)", "distribución normal confirmada"
    if abs(skew) > 1:
        return "IQR ajustado o log-transform + Z-score", f"distribución asimétrica (skew={skew:+.2f})"
    return "Z-score modificado (MAD)", "normalidad dudosa, usar robusto"
 
print(f"\n  {'Variable':<30} {'Método recomendado':<42} {'Razón'}")
print(f"  {'-'*30} {'-'*42} {'-'*35}")
for col in COLS_NUM:
    info = resumen[col]
    metodo, razon = elegir_metodo_outlier(
        info["skew"], info["kurt"], info["p_shapiro"], info["n"]
    )
    print(f"  {col:<30} {metodo:<42} {razon}")
 
"""
RESUMEN DEL ÁRBOL DE DECISIÓN:
 
  ¿n < 30?
  ├── SÍ → Z-score modificado (MAD)
  │         La SD es inestable con pocos datos. MAD es más robusto.
  └── NO
      ├── ¿Shapiro p > 0.05 Y |skew| < 0.5? (normal)
      │   ├── SÍ → Z-score estándar |z| > 3
      │   │         Media y SD representan bien la distribución.
      │   └── NO
      │       ├── ¿|skew| > 1? (muy asimétrica)
      │       │   ├── SÍ → Transformar (log/sqrt) + Z-score
      │       │   │      ó IQR con factor ajustado (1.5 o 3.0)
      │       │   └── NO (asimetría moderada)
      │       │       → Z-score modificado (MAD)
      │       └── ¿Multimodal? → DBSCAN o Isolation Forest
 
ALTERNATIVAS AVANZADAS (no implementadas aquí):
  • Isolation Forest: crea árboles que "aislan" puntos anómalos.
    No asume ninguna distribución. Ideal para datos multivariados.
  • DBSCAN: agrupa puntos por densidad; los que no pertenecen
    a ningún grupo son outliers. Requiere ajustar epsilon y min_samples.
  • Local Outlier Factor (LOF): compara densidad local de un punto
    con la de sus vecinos. Detecta outliers relativos al contexto.
"""
 
 
# ══════════════════════════════════════════════════════════════
# PASO D — APLICAR EL MÉTODO CORRECTO SEGÚN LA DISTRIBUCIÓN
# ══════════════════════════════════════════════════════════════
 
print("\n" + "=" * 70)
print("  DETECCIÓN DE OUTLIERS CON MÉTODO ADAPTADO A CADA DISTRIBUCIÓN")
print("=" * 70)
 
def z_score_estandar(serie, umbral=3.0):
    z = (serie - serie.mean()) / serie.std()
    return z[np.abs(z) > umbral]
 
def z_score_modificado(serie, umbral=3.5):
    med = serie.median()
    mad = np.median(np.abs(serie - med))
    if mad == 0:
        return pd.Series(dtype=float)
    z = 0.6745 * (serie - med) / mad
    return z[np.abs(z) > umbral]
 
def iqr_ajustado(serie, factor=1.5):
    Q1 = serie.quantile(0.25)
    Q3 = serie.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - factor * IQR
    upper = Q3 + factor * IQR
    return serie[(serie < lower) | (serie > upper)]
 
def log_transform_z(serie, umbral=3.0):
    """Para distribuciones con sesgo positivo (cola derecha)."""
    serie_pos = serie[serie > 0]  # log no aplica a ceros o negativos
    log_s = np.log1p(serie_pos)   # log(1+x) para manejar valores pequeños
    z = (log_s - log_s.mean()) / log_s.std()
    flagged_idx = z[np.abs(z) > umbral].index
    return serie_pos[flagged_idx]
 
"""
DECISIÓN: implementar 4 funciones de detección separadas
  Qué hice   : Encapsulé cada método en su propia función limpia,
               con un único argumento de umbral configurable.
  Por qué    : Facilita aplicar el método correcto a cada columna
               según el árbol de decisión del paso anterior.
               También hace el código testeable unitariamente.
  Alternativa: Usar sklearn.preprocessing.RobustScaler +
               detección por percentil. Válido pero menos didáctico.
  Teoría IQR : El factor 1.5 es la regla de Tukey (1977) y corresponde
               aproximadamente a ±2.7 SD en una normal. Factor 3.0
               es más conservador (extremo lejano en el boxplot).
               Para distribuciones muy sesgadas se puede elevar el
               factor a 2.0 o 3.0 para no ser demasiado agresivo.
  Teoría log : Una distribución log-normal (común en ingresos, precios)
               se vuelve normal al tomar logaritmo. Aplicar Z-score
               DESPUÉS de la transformación es correcto teóricamente.
               np.log1p(x) = log(1+x) evita log(0) = -∞.
"""
 
for col in COLS_NUM:
    info   = resumen[col]
    serie  = df[col].dropna()
    metodo, _ = elegir_metodo_outlier(info["skew"], info["kurt"],
                                       info["p_shapiro"], info["n"])
 
    if "log" in metodo.lower():
        outliers = log_transform_z(serie)
        metodo_usado = "Log-transform + Z-score"
    elif "modificado" in metodo.lower():
        outliers = z_score_modificado(serie)
        metodo_usado = "Z-score modificado (MAD)"
    elif "estándar" in metodo.lower():
        outliers = z_score_estandar(serie)
        metodo_usado = "Z-score estándar"
    else:
        outliers = iqr_ajustado(serie)
        metodo_usado = "IQR ajustado"
 
    n_out = len(outliers)
    if n_out > 0:
        vals = ", ".join([f"{v:.1f}" for v in outliers.values[:5]])
        print(f"\n  ⚠️  {col}")
        print(f"      Método: {metodo_usado}")
        print(f"      Outliers ({n_out}): {vals}{'...' if n_out > 5 else ''}")
    else:
        print(f"\n  ✅  {col}  → sin outliers  [{metodo_usado}]")
 
 
# ══════════════════════════════════════════════════════════════
# PASO E — VISUALIZACIÓN DE LA REGLA DE DECISIÓN DE OUTLIERS
# ══════════════════════════════════════════════════════════════
 
# Mostrar gráficamente para una variable el efecto del método elegido
col_demo = "ingresos_mensuales"
serie_demo = df[col_demo].dropna()
info_demo  = resumen[col_demo]
 
fig2, axes2 = plt.subplots(1, 3, figsize=(16, 4.5))
fig2.suptitle(f"Comparación de Métodos de Outlier — '{col_demo}'\n"
              f"skew={info_demo['skew']:+.2f}  Shapiro p={info_demo['p_shapiro']:.3f}  "
              f"→ {info_demo['tipo']}",
              fontsize=12, fontweight="bold")
 
metodos_demo = [
    ("Z-score estándar\n(asume normalidad)", z_score_estandar(serie_demo),    "#2196F3"),
    ("Z-score modificado\n(MAD, robusto)",   z_score_modificado(serie_demo),  "#4CAF50"),
    ("IQR ajustado\n(no paramétrico)",        iqr_ajustado(serie_demo),         "#FF9800"),
]
 
for ax, (titulo, outliers_demo, color) in zip(axes2, metodos_demo):
    ax.hist(serie_demo, bins="auto", color="#BDBDBD", edgecolor="white", density=True)
    for v in outliers_demo:
        ax.axvline(v, color=color, lw=2, alpha=0.8)
    ax.set_title(f"{titulo}\n→ {len(outliers_demo)} outlier(s) detectados",
                 fontweight="bold", fontsize=9.5)
    ax.set_xlabel(col_demo)
    ax.set_ylabel("Densidad")
    if len(outliers_demo) > 0:
        vals_str = [f"{v:.0f}" for v in sorted(outliers_demo.values)]
        ax.text(0.97, 0.95, "Outliers:\n" + "\n".join(vals_str),
                transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color=color, fontweight="bold")
 
plt.tight_layout()
plt.savefig(OUTPUT + "fig_comparacion_metodos_outlier.png", dpi=150,
            bbox_inches="tight", facecolor="white")
plt.close()
print(f"\n  ✅ fig_comparacion_metodos_outlier.png guardado")
 
 
print("""
=================================================================
  CONCLUSIÓN: ¿POR QUÉ LA DISTRIBUCIÓN IMPORTA?
=================================================================
 
  Supón que 'ingresos_mensuales' tiene skew = +2 (cola derecha).
  La media es más alta que la mediana porque unos pocos clientes
  con ingresos muy altos la "jalan" hacia arriba.
 
  Si aplicas Z-score ESTÁNDAR:
    → La media inflada hace que muchos valores normales parezcan
      "lejos de la media" → FALSOS POSITIVOS (marcas como outlier
      algo que no lo es).
 
  Si aplicas Z-score MODIFICADO (MAD):
    → Usa la mediana, que NO se mueve por los extremos.
    → Detecta correctamente solo los valores verdaderamente anómalos.
 
  Si transformas con log y luego Z-score:
    → Conviertes la distribución asimétrica en aproximadamente normal.
    → Z-score estándar funciona correctamente en el espacio log.
    → Los outliers en escala log son outliers "multiplicativos"
      (10x más que el típico), que suelen ser errores de captura.
 
  REGLA DE ORO:
  "Elige el método de outlier que sea CONSISTENTE con los supuestos
   distribucionales de tu variable, no el más conveniente."
=================================================================
""")