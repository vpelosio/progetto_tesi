# Progetto Tesi di Laurea

Implementazione e tuning di un algoritmo per la riduzione della CO2 negli incroci semaforici.
---

## Setup dell'ambiente (su linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip3 install -r requirements.txt
```

## Ottimizzazione e benchmark (scegli N per numero core cpu):
```bash
python run_optimize.py --algo stl2 --trials 100 --episodes-per-type 10 --n-jobs N
python run_benchmark.py --candidate stl2 --params logs/optimization_stl2/best_stl2_params.json --n-jobs N

python run_optimize.py --algo stl12 --trials 100 --episodes-per-type 10 --n-jobs N
python run_benchmark.py --candidate stl12 --params logs/optimization_stl12/best_stl12_params.json --n-jobs N

python run_optimize.py --algo improved_stl --trials 100 --episodes-per-type 10 --n-jobs N
python run_benchmark.py --candidate improved_stl --params logs/optimization_improved_stl/best_improved_stl_params.json --n-jobs N
```

### Dati per episodio

A ogni esecuzione completata, `run_benchmark.py` stampa il percorso di un nuovo file
`logs/benchmark_<candidate>_tuned/episode_results_*.json`, anche senza `--print-breakdown`.
Il file contiene la versione di SUMO, i parametri dei due controllori e una voce per ogni episodio del banco.
Ogni voce riporta il seme (`episode`), lo scenario, la domanda richiesta e le misure
appaiate di STL2 predefinito (`baseline`) e del controllore in esame (`candidate`).

| Campo per controllore | Significato |
| --- | --- |
| `vehicles_generated` | Veicoli effettivamente generati per l'episodio. |
| `vehicles_departed` | Veicoli entrati nella rete entro l'ultimo passo simulato. |
| `vehicles_arrived` | Veicoli arrivati a destinazione entro lo stesso passo. |
| `co2`, `co2_avg` | Emissioni di CO₂ registrate in totale (g) e per veicolo generato (g/veicolo). |
| `travel_time`, `waiting_time` | Tempo di viaggio e tempo di attesa osservati, sommati su tutti i veicoli (s). |
| `end_time_s`, `stop_reason` | Tempo simulato finale (s) e motivo dell'arresto. `no_remaining_vehicles` indica che SUMO ha esaurito il traffico atteso, `time_limit` che ha raggiunto il limite con traffico residuo. |

La differenza `vehicles_generated - vehicles_departed` conta i veicoli ancora da inserire a fine episodio.
La differenza `vehicles_departed - vehicles_arrived` conta quelli entrati che non hanno raggiunto la destinazione entro quel momento.
Il campo `co2_avg_gain_pct` esprime il guadagno percentuale del candidato rispetto alla baseline sullo stesso episodio.
Il JSON conserva la precisione dei valori calcolati prima dell'arrotondamento per la stampa a video.
