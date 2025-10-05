# ===============================
# PROMETHEUS - BEYOND 🔥🚀
# ===============================
import math
from rocketpy import Environment, Flight, Function, Rocket, SolidMotor
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.ticker import MultipleLocator
import csv
from tqdm import tqdm
import imageio.v2 as imageio
import zipfile
from lxml import etree
import io
import os
import re
import pandas as pd
from typing import Optional, Tuple
import unicodedata

# Caminhos Padrão
CAMINHO_ARQUIVO_PADRAO = r"Prometheus.ork"
CAMINHO_CSV_PADRAO = r"DadosOpenRocket.csv"

# ----------------------------------------
# Helpers
# ----------------------------------------
def num(x):
    if x is None:
        return None
    s = str(x).strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None

def to_mm(m):
    return None if m is None else round(m * 1000.0, 2)

def _read_textfile_from_zip(zf: zipfile.ZipFile, name: str) -> str:
    with zf.open(name) as f:
        return f.read().decode("utf-8")

def _safe_int(x):
    v = num(x)
    return int(v) if v is not None else None

def _strip_accents_lower(s: str) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return s.strip()

def _find_header_line_and_events(csv_path: str):
    header_idx = None
    header_cols = None
    eventos = {}

    with open(csv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("#") and "Tempo (s)" in s and "," in s:
            header_idx = i
            header_line = s.lstrip("#").strip()
            header_cols = [c.strip() for c in header_line.split(",")]
            break

    ev_rx = re.compile(r"#\s*Event\s+(.*?)\s+occurred at t=([\-0-9\.eE]+)\s+seconds")
    for line in lines:
        m = ev_rx.search(line)
        if m:
            nome = m.group(1).strip()
            t = float(m.group(2))
            eventos[nome] = t

    return header_idx, header_cols, eventos

def _find_col(df: pd.DataFrame, alvo: str) -> Optional[str]:
    alvo_n = _strip_accents_lower(alvo)
    for col in df.columns:
        if _strip_accents_lower(col).startswith(alvo_n):
            return col
    return None

# ----------------------------------------
# Abrir .ork
# ----------------------------------------
def abrir_projeto_ork(caminho: str) -> Tuple[etree._Element, Optional[zipfile.ZipFile], Optional[str]]:
    try:
        with open(caminho, "rb") as f:
            data = f.read()
        try:
            root = etree.fromstring(data)
            return root, None, None
        except etree.XMLSyntaxError:
            pass
    except FileNotFoundError:
        raise

    try:
        zf = zipfile.ZipFile(caminho, "r")
        base_zip = caminho
        cand = None
        for n in zf.namelist():
            low = n.lower()
            if low.endswith(".ork") or low.endswith(".xml"):
                cand = n
                break
        if not cand:
            raise FileNotFoundError("Nenhum .ork/.xml encontrado dentro do ZIP.")
        xml_text = _read_textfile_from_zip(zf, cand)
        root = etree.fromstring(xml_text.encode("utf-8"))
        return root, zf, base_zip
    except zipfile.BadZipFile:
        pass

    raise ValueError("Arquivo não é XML válido nem ZIP válido com .ork/.xml.")

# ----------------------------------------
# Extração de Estrutura
# ----------------------------------------
def extrair_ogiva(root):
    nc = root.find(".//nosecone")
    if nc is None:
        return None
    return {
        "comprimento_mm": to_mm(num(nc.findtext("length"))),
        "diametro_mm": to_mm(num(nc.findtext("diameter"))) or to_mm(2 * num(nc.findtext("aftradius"))) if nc.findtext("diameter") or nc.findtext("aftradius") else None,
        "forma": nc.findtext("shape"),
        "parametro_forma": num(nc.findtext("shapeparameter"))
    }

def extrair_tubo(root, diam_ogiva_mm):
    bt = root.find(".//bodytube")
    if bt is None:
        return None
    thick = num(bt.findtext("thickness"))
    outer_r = num(bt.findtext("outerradius"))
    diam_ext = to_mm(2 * outer_r) if outer_r else diam_ogiva_mm
    diam_int = to_mm(2 * (outer_r - thick)) if outer_r and thick else None
    dados = {
        "comprimento_mm": to_mm(num(bt.findtext("length"))),
        "diametro_externo_mm": diam_ext,
        "espessura_mm": to_mm(thick),
        "diametro_interno_mm": diam_int,
        "aletas": []
    }
    for finset in bt.findall(".//trapezoidfinset"):
        dados["aletas"].append({
            "numero": _safe_int(finset.findtext("fincount")),
            "corda_raiz_mm": to_mm(num(finset.findtext("rootchord"))),
            "corda_dica_mm": to_mm(num(finset.findtext("tipchord"))),
            "altura_mm": to_mm(num(finset.findtext("height")))
        })
    return dados

def extrair_boattail(root, diam_ogiva_mm):
    tr = root.find(".//transition")
    if tr is None:
        return None
    front_r = num(tr.findtext("outerradius"))
    aft_r = num(tr.findtext("aftradius"))
    return {
        "comprimento_mm": to_mm(num(tr.findtext("length"))),
        "diametro_dianteiro_mm": to_mm(2 * front_r) if front_r else diam_ogiva_mm,
        "diametro_popa_mm": to_mm(2 * aft_r) if aft_r else None,
        "forma": tr.findtext("shape"),
        "parametro_forma": num(tr.findtext("shapeparameter"))
    }

# ----------------------------------------
# Extração de Dados de Voo
# ----------------------------------------
def extrair_dados_voo_csv(caminho_csv):
    if not os.path.exists(caminho_csv):
        return {}

    header_idx, header_cols, eventos = _find_header_line_and_events(caminho_csv)
    df = pd.read_csv(
        caminho_csv,
        skiprows=header_idx + 1,
        names=header_cols,
        header=None,
        comment="#",
        engine="python"
    )

    dados = {"estatisticas": {}, "curvas": {}, "eventos": eventos}

    tempo_col = _find_col(df, "tempo (s)")
    alt_col = _find_col(df, "altitude (m)")
    vel_col = _find_col(df, "velocidade total (m/s)")
    acc_col = _find_col(df, "aceleracao total ms2") or _find_col(df, "aceleracao total")
    cg_col = _find_col(df, "localizacao do cg")
    cp_col = _find_col(df, "localizacao do cp")
    massa_col = _find_col(df, "massa g")
    mp_col = _find_col(df, "massa do propelente g")
    cd_col  = _find_col(df, "coeficiente de arrasto")
    arr_col = _find_col(df, "forca de arrasto")

    lat_col = _find_col(df, "latitude")
    lon_col = _find_col(df, "longitude")
    ix_col  = _find_col(df, "momento de inercia longitudinal")
    iz_col  = _find_col(df, "momento de inercia de rotacao")

    if alt_col:
        alt = pd.to_numeric(df[alt_col], errors="coerce")
        dados["apogeu_m"] = round(float(alt.max()), 3)

    if vel_col:
        vel = pd.to_numeric(df[vel_col], errors="coerce")
        dados["velocidade_max_m_s"] = round(float(vel.max()), 3)

    if acc_col:
        acc = pd.to_numeric(df[acc_col], errors="coerce")
        dados["aceleracao_max_m_s2"] = round(float(acc.max()), 3)

    if cg_col:
        cg = pd.to_numeric(df[cg_col], errors="coerce")
        dados["cg_mm"] = round(float(cg.max()) * 10.0, 2)

    if cp_col:
        cp = pd.to_numeric(df[cp_col], errors="coerce")
        dados["cp_mm"] = round(float(cp.max()) * 10.0, 2)

    if massa_col and mp_col:
        massa = pd.to_numeric(df[massa_col], errors="coerce") / 1000.0
        mp = pd.to_numeric(df[mp_col], errors="coerce") / 1000.0
        dados["massa_total_kg"] = round(massa.max(), 3)
        dados["massa_semmotor_kg"] = round(massa.max() - mp.max(), 3)
        dados["massa_final_kg"] = round(massa.min(), 3)

    if tempo_col is not None:
        t = pd.to_numeric(df[tempo_col], errors="coerce")
        dados["tempo_voo_total_s"] = round(float(t.max()), 3)

        if lat_col and lon_col:
            idx0 = (t - 0.0).abs().idxmin()
            lat = pd.to_numeric(df[lat_col], errors="coerce").iloc[idx0]
            lon = pd.to_numeric(df[lon_col], errors="coerce").iloc[idx0]
            dados["latitude_inicial"] = round(float(lat), 6)
            dados["longitude_inicial"] = round(float(lon), 6)

        if "BURNOUT" in eventos:
            t_burnout = eventos["BURNOUT"]
            idx = (t - t_burnout).abs().idxmin()

            if cd_col:
                cd = pd.to_numeric(df[cd_col], errors="coerce")
                dados["cd_no_burnout"] = round(float(cd.iloc[idx]), 4)
            if arr_col:
                arr = pd.to_numeric(df[arr_col], errors="coerce")
                dados["arrasto_no_burnout"] = round(float(arr.iloc[idx]), 4)
            if ix_col:
                ix = pd.to_numeric(df[ix_col], errors="coerce")
                dados["inercia_i_burnout"] = round(float(ix.iloc[idx]), 6)
            if iz_col:
                iz = pd.to_numeric(df[iz_col], errors="coerce")
                dados["inercia_z_burnout"] = round(float(iz.iloc[idx]), 6)

    return dados

# ----------------------------------------
# Constantes do Prometheus
# ----------------------------------------
def load_opdecoder_into_prometheus(globals_dict,
                              caminho_ork: str = CAMINHO_ARQUIVO_PADRAO,
                              caminho_csv: str = CAMINHO_CSV_PADRAO):
    """
    Lê o .ork e .csv e aplica todos os parâmetros possíveis.
    Se não encontrar, usa valores fixos.
    """
    # Valores Fixos
    defaults = {
        "radius": 0.0395,
        "nose_length": 0.15,
        "fin_span": 0.085,
        "fin_root_chord": 0.11,
        "fin_tip_chord": 0.04,
        "fin_count": 3,
        "tail_top_radius": 0.0395,
        "tail_bottom_radius": 0.018325,
        "tail_length": 0.0352,
        "rocket_mass_input": 4.83,
        "rocket_mass_includes_motor": True,
    }

    for k,v in defaults.items():
        globals_dict[k] = v

    try:
        root, zip_ctx, base_zip = abrir_projeto_ork(caminho_ork)
    except Exception as e:
        print(f"[opdecoder] {e} — usando valores fixos padrão.")
        return

    ogiva = extrair_ogiva(root)
    tubo = extrair_tubo(root, ogiva["diametro_mm"] if ogiva and ogiva.get("diametro_mm") else None)
    boattail = extrair_boattail(root, ogiva["diametro_mm"] if ogiva and ogiva.get("diametro_mm") else None)
    dados_voo = extrair_dados_voo_csv(caminho_csv)

    applied = {}

    if tubo and tubo.get("diametro_externo_mm"):
        diam_m = tubo["diametro_externo_mm"] / 1000.0
        globals_dict["radius"] = diam_m/2.0
        applied["radius"] = diam_m/2.0

    if ogiva and ogiva.get("comprimento_mm"):
        globals_dict["nose_length"] = ogiva["comprimento_mm"] / 1000.0
        applied["nose_length"] = globals_dict["nose_length"]

    if tubo and tubo.get("aletas"):
        a = tubo["aletas"][0]
        if a.get("corda_raiz_mm"):
            globals_dict["fin_root_chord"] = a["corda_raiz_mm"] / 1000.0
            applied["fin_root_chord"] = globals_dict["fin_root_chord"]
        if a.get("corda_dica_mm"):
            globals_dict["fin_tip_chord"] = a["corda_dica_mm"] / 1000.0
            applied["fin_tip_chord"] = globals_dict["fin_tip_chord"]
        if a.get("altura_mm"):
            globals_dict["fin_span"] = a["altura_mm"] / 1000.0
            applied["fin_span"] = globals_dict["fin_span"]
        if a.get("numero"):
            globals_dict["fin_count"] = int(a["numero"])
            applied["fin_count"] = globals_dict["fin_count"]

    if boattail:
        # [m]
        top_m = boattail.get("diametro_dianteiro_mm") / 1000.0 if boattail.get("diametro_dianteiro_mm") else None
        bottom_m = boattail.get("diametro_popa_mm") / 1000.0 if boattail.get("diametro_popa_mm") else None

        # Evitar Divisão por Zero
        if top_m and bottom_m and abs(top_m - bottom_m) > 1e-6:
            globals_dict["tail_top_radius"] = top_m / 2.0
            globals_dict["tail_bottom_radius"] = bottom_m / 2.0
            applied["tail_top_radius"] = globals_dict["tail_top_radius"]
            applied["tail_bottom_radius"] = globals_dict["tail_bottom_radius"]
        else:
            # Mantém Defaults
            print("[INFO] Tail não adicionado ou raios iguais — mantendo valores fixos.")

    if boattail.get("comprimento_mm"):
        globals_dict["tail_length"] = boattail["comprimento_mm"] / 1000.0
        applied["tail_length"] = globals_dict["tail_length"]

    if dados_voo:
        if dados_voo.get("massa_total_kg"):
            globals_dict["rocket_mass_input"] = dados_voo["massa_total_kg"]
            applied["rocket_mass_input"] = globals_dict["rocket_mass_input"]
        if dados_voo.get("massa_semmotor_kg"):
            globals_dict["rocket_mass_includes_motor"] = True
        if dados_voo.get("cg_mm"):
            globals_dict["cg_mm"] = dados_voo["cg_mm"]
        if dados_voo.get("cp_mm"):
            globals_dict["cp_mm"] = dados_voo["cp_mm"]
        if dados_voo.get("latitude_inicial"):
            globals_dict["site_latitude"] = dados_voo["latitude_inicial"]
        if dados_voo.get("longitude_inicial"):
            globals_dict["site_longitude"] = dados_voo["longitude_inicial"]
        if dados_voo.get("cd_no_burnout"):
            globals_dict["cd_off"] = dados_voo["cd_no_burnout"]
        if dados_voo.get("arrasto_no_burnout"):
            globals_dict["arrasto_no_burnout"] = dados_voo["arrasto_no_burnout"]
        if dados_voo.get("inercia_i_burnout"):
            globals_dict["inertia_i"] = dados_voo["inercia_i_burnout"]
        if dados_voo.get("inercia_z_burnout"):
            globals_dict["inertia_z"] = dados_voo["inercia_z_burnout"]

    if applied:
        msg_parts = [f"{k}={v}" for k,v in applied.items()]
        print(f"[opdecoder] Carregou {caminho_ork}. Parâmetros aplicados: " + ", ".join(msg_parts))
    else:
        print(f"[opdecoder] {caminho_ork} lido, mas nenhum parâmetro aplicável — usando valores fixos.")

    try:
        if zip_ctx is not None:
            zip_ctx.close()
    except Exception:
        pass
    print_relatorio_foguete(ogiva, tubo, boattail,
                        dados_voo,
                        dados_voo.get("eventos", {}))
    return ogiva, tubo, boattail, dados_voo

radius = 0.0395
inertia_i = 0.442
inertia_z = 0.004
distance_rocket_nozzle = -0.545
nose_length = 0.15
nose_distance_to_cm = 0.755
fin_span = 0.085
fin_root_chord = 0.11
fin_tip_chord = 0.04
fin_distance_to_cm = -0.3998
rail_length_default = 2.75
tail_top_radius = 0.0395
tail_bottom_radius = 0.018325
tail_length = 0.0352
tail_position = -0.5098

rocket_mass_input = 5.791
rocket_mass_includes_motor = True

# Print do Relatório
def print_relatorio_foguete(ogiva, tubo, boattail, dados_voo, eventos):
    print("========================================")
    print(" FOGUETE: Prometheus")
    print("========================================\n")
    print("=== ESTRUTURA ===\n")

    if ogiva:
        print("--- OGIVA ---")
        print(f"Comprimento: {ogiva['comprimento_mm']} mm")
        print(f"Diâmetro: {ogiva['diametro_mm']} mm")
        print(f"Forma: {ogiva['forma']}")
        print(f"Parâmetro de Forma: {ogiva['parametro_forma']}\n")

    if tubo:
        print("--- TUBO DO CORPO ---")
        print(f"Comprimento: {tubo['comprimento_mm']} mm")
        print(f"Diâmetro Externo: {tubo['diametro_externo_mm']} mm\n")

        if tubo['aletas']:
            a = tubo['aletas'][0]
            print("--- ALETAS ---")
            print(f"Número: {a['numero']}")
            print(f"Corda Raiz: {a['corda_raiz_mm']} mm")
            print(f"Corda Dica: {a['corda_dica_mm']} mm")
            print(f"Altura: {a['altura_mm']} mm\n")

    if boattail:
        print("\n--- BOATTAIL ---")
        print(f"Comprimento: {boattail['comprimento_mm']} mm")
        print(f"Diâmetro Dianteiro: {boattail['diametro_dianteiro_mm']} mm")
        print(f"Diâmetro de Popa: {boattail['diametro_popa_mm']} mm")
        print(f"Forma: {boattail['forma']}")
        print(f"Parâmetro de Forma: {boattail['parametro_forma']}\n")

    if dados_voo:
        print("=== DADOS DE VOO ===")
        print(f"Apogeu: {dados_voo.get('apogeu_m')} m")
        print(f"Velocidade Máxima: {dados_voo.get('velocidade_max_m_s')} m/s")
        print(f"Aceleração Máxima: {dados_voo.get('aceleracao_max_m_s2')} m/s²")
        print(f"CG (peso máximo): {dados_voo.get('cg_mm')} mm")
        print(f"CP (peso máximo): {dados_voo.get('cp_mm')} mm")
        print(f"Tempo Total de Voo: {dados_voo.get('tempo_voo_total_s')} s")
        print(f"Massa com Motor: {dados_voo.get('massa_total_kg')} kg")
        print(f"Massa sem Motor: {dados_voo.get('massa_semmotor_kg')} kg")
        print(f"Massa Final: {dados_voo.get('massa_final_kg')} kg")
        print(f"Latitude inicial: {dados_voo.get('latitude_inicial')}")
        print(f"Longitude inicial: {dados_voo.get('longitude_inicial')}")
        print(f"Cd no Burnout: {dados_voo.get('cd_no_burnout')}")
        print(f"Arrasto no Burnout: {dados_voo.get('arrasto_no_burnout')} N")
        print(f"Inércia I no Burnout: {dados_voo.get('inercia_i_burnout')}")
        print(f"Inércia Z no Burnout: {dados_voo.get('inercia_z_burnout')}\n")

    if eventos:
        print("=== EVENTOS ===")
        for nome, t in eventos.items():
            print(f"{nome}: t={t}s")


# ===============================
# Carrega Parâmetros do .ork/.csv ou Mantém Fixos
# ===============================
ogiva, tubo, boattail, dados_voo = load_opdecoder_into_prometheus(
    globals(),
    caminho_ork="Prometheus.ork",
    caminho_csv="DadosOpenRocket.csv"
)


# ===========================
# Constantes do Motor
# ===========================
motor_specs = {
    "burn_time": 1.657,
    "center_of_dry_mass_position": 0.1885,
    "chamber_height": 0.29885,
    "chamber_radius": 0.022225,
    "dry_inertia": (0.0616928, 0.0616928, 0.002689667),
    "dry_mass": 0.484,
    "grain_number": 1,
    "nozzle_radius": 0.015,
    "propellant_mass_ref": 1.060,
    "wet_mass": 1.300,
}
thrust_file = "H500 - 6Th LASC.eng"

# ===========================
# Local de Lançamento
# ===========================
site_latitude = -21.90795
site_longitude = -48.96146
site_elevation = 495
launch_pad_azimuth = 90.0
launch_pad_elevation = 80.0 
wind_speed_kmh = 10.0
wind_speed_ms = wind_speed_kmh * 1000.0 / 3600.0 
wind_u_surface = -wind_speed_ms
wind_v_surface = 0.0

# ===========================
# Ambiente
# ===========================
env = Environment(
    gravity=9.787774711,
    latitude=site_latitude,
    longitude=site_longitude,
    date=(2025, 11, 5, 13),
    elevation=site_elevation,
)

env.set_atmospheric_model(type="standard_atmosphere")

env.set_atmospheric_model(
    type="custom_atmosphere",
    wind_u=[(0, wind_u_surface), (500, wind_u_surface), (1000, wind_u_surface), (5000, wind_u_surface)],
    wind_v=[(0, wind_v_surface), (500, wind_v_surface), (1000, wind_v_surface), (5000, wind_v_surface)],
)

env.max_expected_height = 2000
env.info()

# ===========================
# Aerodinâmica
# ===========================
cd_off = 0.399
cd_on = 0.351

base_drag = Function(
    [
        (0.015, 0.399),
        (0.03,  0.348),
        (0.06,  0.339),
        (0.08,  0.339),
        (0.12,  0.34),
        (0.16,  0.3414),
        (0.18,  0.342),
        (0.22,  0.345),
        (0.26,  0.348),
        (0.30,  0.351),
    ],
    "Mach",
    "base",
    "linear",
    "constant",
)

# ===========================
# Motor
# ===========================
r_o = motor_specs.get("chamber_radius", 0.022225)
r_i = 0.0
h = motor_specs.get("chamber_height", 0.29885)
n = motor_specs.get("grain_number", 1)
if r_o and h and n and motor_specs.get("propellant_mass_ref", None) is not None:
    grain_volume = math.pi * (r_o**2 - r_i**2) * h * n
    density = motor_specs["propellant_mass_ref"] / grain_volume
else:
    density = None

def create_motor(scale=1.0):
    m = SolidMotor(
        thrust_source=thrust_file,
        burn_time=motor_specs.get("burn_time", 1.657),
        dry_mass=motor_specs.get("dry_mass", 0.484),
        dry_inertia=motor_specs.get("dry_inertia", (0.0616928, 0.0616928, 0.002689667)),
        center_of_dry_mass_position=motor_specs.get("center_of_dry_mass_position", 0.1885),
        grains_center_of_mass_position=motor_specs.get("center_of_dry_mass_position", 0.0),
        grain_number=n,
        grain_separation=0.0,
        grain_density=density if density is not None else 1000.0,
        grain_outer_radius=r_o if r_o else 0.01,
        grain_initial_inner_radius=r_i,
        grain_initial_height=h if h else 0.01,
        nozzle_radius=motor_specs.get("nozzle_radius", 00.015),
        throat_radius=0.015,
        interpolation_method="linear",
    )
    try:
        m.thrust *= scale
    except Exception:
        pass
    return m

# ===========================
# Voo
# ===========================
class _FluidPlots:
    def __init__(self, flight):
        self.flight = flight

    def all(self):
        f = self.flight
        fig, axs = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

        fig.patch.set_facecolor("#111e32")

        # Altitude
        axs[0].plot(f.time, f.altitude[:, 1], color="#e46413", label="Altitude")
        axs[0].set_ylabel("Altitude [m]", fontweight="bold", color="#e46413")
        axs[0].grid(True, linestyle="--", linewidth=0.8)

        # Velocidade
        axs[1].plot(f.time, f.vz[:, 1], color="#e46413", label="Velocity")
        axs[1].set_ylabel("Velocity [m/s]", fontweight="bold", color="#e46413")
        axs[1].grid(True, linestyle="--", linewidth=0.8)

        # Aceleração
        axs[2].plot(f.time, f.az[:, 1], color="#e46413", label="Acceleration")
        axs[2].set_xlabel("Time [s]", fontweight="bold", color="#e46413")
        axs[2].set_ylabel("Acceleration (m/s²)", fontweight="bold", color="#e46413")
        axs[2].grid(True, linestyle="--", linewidth=0.8)

        for ax in axs:
            ax.xaxis.set_major_locator(MultipleLocator(6)) 
            ax.yaxis.set_major_locator(MultipleLocator(120))
            ax.tick_params(axis="both", labelsize=8, colors="#e46413")
            ax.legend(fontsize=8)

        fig.suptitle(
            "Flight Charts - Prometheus",
            fontsize=14,
            fontweight="bold",
            color="#e46413"
        )

        plt.tight_layout()
        plt.show()

# ===========================
# Simulações
# ===========================
flights = []
rail_length_used_for_results = []
for tscale in np.linspace(1.4, 1.9, 6):
    m = create_motor(scale=tscale)

    if rocket_mass_includes_motor:
        rocket_mass_wo_motor = rocket_mass_input - motor_specs.get("wet_mass", 0.0)
        if rocket_mass_wo_motor <= 0:
            rocket_mass_wo_motor = 0.1
    else:
        rocket_mass_wo_motor = rocket_mass_input

    rocket = Rocket(
        radius=radius,
        mass=rocket_mass_wo_motor,
        inertia=(inertia_i, inertia_i, inertia_z),
        power_off_drag=cd_off,
        power_on_drag=cd_on,
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor=m, position=distance_rocket_nozzle)
    rocket.add_nose(length=nose_length, kind="ogive", position=nose_distance_to_cm)
    rocket.add_trapezoidal_fins(n=3, span=fin_span, root_chord=fin_root_chord, tip_chord=fin_tip_chord, position=fin_distance_to_cm)
    rocket.add_tail(top_radius=tail_top_radius, bottom_radius=tail_bottom_radius, length=tail_length, position=tail_position)
    rocket.add_parachute("Drogue", cd_s=1, trigger="apogee", sampling_rate=105, lag=0)
    rocket.power_off_drag = base_drag
    rocket.power_on_drag = base_drag

    trial_rail_length = float(rail_length_default) if rail_length_default is not None else 4.0

    flight = Flight(
        rocket=rocket,
        environment=env,
        rail_length=trial_rail_length,
        inclination=launch_pad_elevation,
        heading=launch_pad_azimuth,
        terminate_on_apogee=False,
    )

    apogee_agl = float(flight.apogee - env.elevation)
    if apogee_agl >= 3000.0 and trial_rail_length < 6.0:
        trial_rail_length = 6.0
        flight = Flight(
          rocket=rocket,
          environment=env,
          rail_length=trial_rail_length,
          inclination=launch_pad_elevation,
          heading=launch_pad_azimuth,
          terminate_on_apogee=False,
    )
    apogee_agl = float(flight.apogee - env.elevation)

    flights.append(flight)
    rail_length_used_for_results.append(trial_rail_length)
    print(f"tscale={tscale:.2f} -> apogeu AGL = {apogee_agl:.1f} m, rail_length used = {trial_rail_length} m")

plots = _FluidPlots(flights[-1])
plots.all()

rocket.draw()
print("Impulso total =", m.total_impulse)






# ===========================
# Trajetória 3D Ajustada
# ===========================
def custom_trajectory_3d(flights):

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor("white")

    # ======= Plotar Todas as Trajetórias =======
    for i, flight in enumerate(flights[:-1]): 
        ax.plot(
            flight.x[:, 1],
            flight.y[:, 1],
            flight.altitude[:, 1],
            linewidth=1,
            color="gray",
            alpha=0.4,
            label="TScale ≠ 1" if i == 0 else None,
        )

    # ======= Trajetória Nominal =======
    nominal = flights[-1]
    X, Y, Z = nominal.x[:, 1], nominal.y[:, 1], nominal.altitude[:, 1]

    ax.plot(
        X, Y, Z,
        linewidth=2,
        color="#0a234c",
        label="TScale = 1.0",
    )

    # ======= Linhas Auxiliares =======
    ax.plot(X, Y, [0]*len(Z), linestyle="--", color="black", linewidth=1, alpha=0.6)
    ax.plot(X, [0]*len(Y), Z, linestyle="--", color="black", linewidth=1, alpha=0.6)
    ax.plot([0]*len(X), Y, Z, linestyle="--", color="black", linewidth=1, alpha=0.6)

    # ======= Pontos inicial e final =======
    ax.scatter(X[0], Y[0], Z[0], color="black", marker="o", s=40)
    ax.scatter(X[-1], Y[-1], Z[-1], color="red", marker="X", s=60)

    # ======= Rótulos =======
    ax.set_xlabel("X [m]", fontweight="bold")
    ax.set_ylabel("Y [m]", fontweight="bold")
    ax.set_zlabel("Altitude [m]", fontweight="bold")
    ax.set_title("Prometheus - Trajetória", fontsize=14, fontweight="bold", color="#111e32", pad=20)

    # ======= Aparência =======
    ax.legend()
    ax.set_box_aspect([1, 1, 2]) 
    ax.grid(True, linestyle="--", linewidth=0.4, color="lightgray")

    plt.show()

custom_trajectory_3d(flights)

# ===========================
# Monte Carlo
# ===========================
from matplotlib.patches import Ellipse

N = 500
impact_x, impact_y, apogees = [], [], []
apogee_x, apogee_y = [], []

for i in tqdm(range(N), desc="Simulando MonteCarlo - Prometheus"):
    m = create_motor(scale=np.random.normal(1.8, 0.03))
    rocket_mc = Rocket(
        radius=radius,
        mass=rocket.mass,
        inertia=(inertia_i, inertia_i, inertia_z),
        power_off_drag=cd_off,
        power_on_drag=cd_on,
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket_mc.add_motor(m, position=distance_rocket_nozzle)
    rocket_mc.add_nose(length=nose_length, kind="ogive", position=nose_distance_to_cm)
    rocket_mc.add_trapezoidal_fins(
        n=3,
        span=fin_span,
        root_chord=fin_root_chord,
        tip_chord=fin_tip_chord,
        position=fin_distance_to_cm,
    )
    rocket_mc.add_tail(
        top_radius=tail_top_radius,
        bottom_radius=tail_bottom_radius,
        length=tail_length,
        position=tail_position,
    )
    rocket_mc.add_parachute("Drogue", cd_s=1, trigger="apogee", sampling_rate=105, lag=0)
    rocket_mc.power_off_drag = base_drag
    rocket_mc.power_on_drag = base_drag

    env_mc = Environment(
        gravity=9.787774711,
        latitude=site_latitude,
        longitude=site_longitude,
        date=(2025, 11, 5, 13),
        elevation=site_elevation,
    )
    env_mc.set_atmospheric_model(type="standard_atmosphere")

    u_scale = np.random.normal(1.0, 0.1)
    v_scale = np.random.normal(0.0, 0.1)
    env_mc.set_atmospheric_model(
        type="custom_atmosphere",
        wind_u=[
            (0, wind_u_surface * u_scale),
            (200, wind_u_surface * u_scale * 0.9),
            (500, wind_u_surface * u_scale * 0.7),
            (2000, wind_u_surface * u_scale * 0.4),
        ],
        wind_v=[
            (0, wind_v_surface * v_scale),
            (200, wind_v_surface * v_scale * 0.9),
            (500, wind_v_surface * v_scale * 0.7),
            (2000, wind_v_surface * v_scale * 0.4),
        ],
    )

    flight_mc = Flight(
        rocket=rocket_mc,
        environment=env_mc,
        rail_length=rail_length_default if rail_length_default is not None else 4.0,
        inclination=launch_pad_elevation + np.random.normal(0, 1.5),
        heading=launch_pad_azimuth + np.random.normal(0, 3),
        terminate_on_apogee=False,
    )

    impact_x.append(float(flight_mc.x_impact))
    impact_y.append(float(flight_mc.y_impact))

    try:
        alt_vec = np.array(flight_mc.altitude)[:, 1]
        idx_max = int(np.nanargmax(alt_vec))
        ax_val = float(np.array(flight_mc.x)[idx_max, 1])
        ay_val = float(np.array(flight_mc.y)[idx_max, 1])
    except Exception:
        ax_val, ay_val = 0.0, 0.0

    apogee_x.append(ax_val)
    apogee_y.append(ay_val)

    
    apogees.append(float(flight_mc.apogee - env_mc.elevation))

impact_x = np.array(impact_x, dtype=float)
impact_y = np.array(impact_y, dtype=float)
apogee_x = np.array(apogee_x, dtype=float)
apogee_y = np.array(apogee_y, dtype=float)
apogees = np.array(apogees, dtype=float)

# ===========================
# Resultados Monte Carlo
# ===========================
plt.figure(figsize=(8, 6), dpi=120, facecolor="#111e32")
counts, bins, patches = plt.hist(
    apogees, 
    bins=20, 
    alpha=1, 
    edgecolor="white", 
    linewidth=1.2, 
    color="#0a234c"
)

bin_centers = 0.5 * (bins[1:] + bins[:-1])
plt.plot(
    bin_centers, counts, "-o", 
    linewidth=1.3, markersize=4, 
    color="#e46413", 
    label="Distribuição"
)

plt.xlabel("Apogee [m]", fontweight="bold", color="#e46413")
plt.ylabel("Frequency", fontweight="bold", color="#e46413")
plt.title("Prometheus - Apogee", fontsize=12, color="#e46413", fontweight="bold")
plt.tick_params(axis="both", labelsize=8, colors="#e46413") 
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=8)
plt.tight_layout()

# Salvar Arquivos
hist_filename = "montecarlo_apogee_hist"
plt.savefig(hist_filename + ".pdf", bbox_inches="tight", pad_inches=0)
plt.savefig(hist_filename + ".svg", bbox_inches="tight", pad_inches=0)
plt.show()

# ===========================
# Plot de Dispersão
# ===========================
def eigsorted(cov):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    return vals[order], vecs[:, order]

valid_imp_idx = np.isfinite(impact_x) & np.isfinite(impact_y)
valid_ap_idx = np.isfinite(apogee_x) & np.isfinite(apogee_y)

impact_x_valid = impact_x[valid_imp_idx]
impact_y_valid = impact_y[valid_imp_idx]
apogee_x_valid = apogee_x[valid_ap_idx]
apogee_y_valid = apogee_y[valid_ap_idx]

plt.figure(num=None, figsize=(8, 6), dpi=150, facecolor="w", edgecolor="k")
ax = plt.subplot(111)

def rescale_coords(x, y, scale=0.1):
    return x * scale, y * scale

impact_x_valid, impact_y_valid = rescale_coords(impact_x_valid, impact_y_valid, scale=0.6)
apogee_x_valid, apogee_y_valid = rescale_coords(apogee_x_valid, apogee_y_valid, scale=0.6)

# Impacto: Elipses
if len(impact_x_valid) >= 2:
    impactCov = np.cov(impact_x_valid, impact_y_valid)
    impactVals, impactVecs = eigsorted(impactCov)
    impactTheta = np.degrees(np.arctan2(*impactVecs[:, 0][::-1]))
    impactW, impactH = 2 * np.sqrt(impactVals)
    for j in [1, 2, 3]:
        impactEll = Ellipse(
            xy=(np.mean(impact_x_valid), np.mean(impact_y_valid)),
            width=impactW * j,
            height=impactH * j,
            angle=impactTheta,
        )
        impactEll.set_facecolor((17/255, 30/255, 50/255, 0.18))
        impactEll.set_edgecolor("#0a234c")
        ax.add_artist(impactEll)

# Apogeu: Elipses
if len(apogee_x_valid) >= 2:
    apogeeCov = np.cov(apogee_x_valid, apogee_y_valid)
    apogeeVals, apogeeVecs = eigsorted(apogeeCov)
    apogeeTheta = np.degrees(np.arctan2(*apogeeVecs[:, 0][::-1]))
    apogeeW, apogeeH = 2 * np.sqrt(apogeeVals)
    for j in [1, 2, 3]:
        apogeeEll = Ellipse(
            xy=(np.mean(apogee_x_valid), np.mean(apogee_y_valid)),
            width=apogeeW * j,
            height=apogeeH * j,
            angle=apogeeTheta,
        )
        apogeeEll.set_facecolor((228/255, 100/255, 19/255, 0.18))
        apogeeEll.set_edgecolor("#e46413")
        ax.add_artist(apogeeEll)

ax.scatter(0, 0, s=40, marker="*", color="black", label="Launch Point")
if len(impact_x_valid):
    ax.scatter(impact_x_valid, impact_y_valid, s=8, marker="v", color="blue", alpha=0.6, label="Impact Points")
if len(apogee_x_valid):
    ax.scatter(apogee_x_valid, apogee_y_valid, s=8, marker="^", color="green", alpha=0.6, label="Apogee Points")

try:
    img = imageio.imread(r"C:\Users\Yago Bernardes\Documents\LASC\LASC.png")
    dx, dy = 0, 0
    scale = 0.00001
    extent = [-800 - dx, 800 - dx, -300 - dy, 300 - dy]
    ax.imshow(img, zorder=0, extent=extent)
except Exception:
    pass

ax.axhline(0, color="black", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.5)
ax.set_xlabel("East [m]")
ax.set_ylabel("North [m]")
ax.set_title("Dispersion Ellipses: Apogee and Impact", fontsize=12, color="#111e32", fontweight="bold")
ax.legend()

ax.set_xlim(-100, 700)
ax.set_ylim(-300, 300)

scale_factor_x = 1.66  
scale_factor_y = 1.73   

xticks = ax.get_xticks()
yticks = ax.get_yticks()

ax.set_xticks(xticks)
ax.set_yticks(yticks)

ax.set_xticklabels([f"{x*scale_factor_x:.0f}" for x in xticks])
ax.set_yticklabels([f"{y*scale_factor_y:.0f}" for y in yticks])

disp_filename = "montecarlo_dispersion"
plt.savefig(disp_filename + ".pdf", bbox_inches="tight", pad_inches=0)
plt.savefig(disp_filename + ".svg", bbox_inches="tight", pad_inches=0)
plt.show()

# ===========================
# CSV
# ===========================
with open("montecarlo_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Apogee_AGL (m)", "Impact X (m)", "Impact Y (m)", "rail_length_used (m)"])
    if len(rail_length_used_for_results) == 0:
        default_rl = rail_length_default if rail_length_default is not None else 4.0
        rl_list = np.repeat(default_rl, len(apogees))
    else:
        rl_list = np.repeat(rail_length_used_for_results[-1], len(apogees))
    for a, x, y, rl in zip(apogees, impact_x, impact_y, rl_list):
        writer.writerow([a, x, y, rl])

print("Monte Carlo completo. Histogram e dispersion plot salvos como:",
      hist_filename + ".pdf", ",", disp_filename + ".pdf")

