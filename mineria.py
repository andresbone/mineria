from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import io, base64

app = Flask(__name__)

@app.route('/mineria/prediccion', methods=['POST'])

def analizar_inventario():
    try:
        # 1. RECEPCIÓN Y PREPARACIÓN
        req_data = request.json
        # Validar que recibimos los datos correctamente
        if not req_data or 'datos' not in req_data:
            print("Error: JSON recibido no contiene la clave 'datos'")
            return jsonify({"error": "JSON invalido: falta clave 'datos'"}), 400

        df = pd.DataFrame(req_data['datos'])
        
        # Validar columnas necesarias
        if 'fecha_ven' not in df.columns or 'cantidad_ven' not in df.columns:
            return jsonify({"error": "Faltan columnas 'fecha_ven' o 'cantidad_ven'"}), 400

        df['fecha_ven'] = pd.to_datetime(df['fecha_ven']).map(pd.Timestamp.toordinal)

        # 2. NORMALIZACIÓN (Sustento de Minería)
        scaler = MinMaxScaler()
        df['cant_norm'] = scaler.fit_transform(df[['cantidad_ven']])

        # 3. REGRESIÓN LINEAL: y = mx + b
        X = df[['fecha_ven']].values
        y = df['cantidad_ven'].values
        
        if len(X) < 2:
             return jsonify({"error": "Insuficientes datos para regresión (min 2 registros)"}), 400

        modelo = LinearRegression().fit(X, y)
        m, b = modelo.coef_[0], modelo.intercept_
        prediccion = modelo.predict([[X[-1][0] + 30]])[0]

        # 4. LÓGICA DE RECOMENDACIÓN DETALLADA
        media = df['cantidad_ven'].mean()
        std_dev = df['cantidad_ven'].std()
        
        # Evitar división por cero
        cv = (std_dev / media) * 100 if media != 0 else 0

        estilo_tendencia = "Creciente" if m > 0 else "Decreciente"
        fuerza = "Sólida" if abs(m) > 0.5 else "Leve"
        riesgo = "Alto" if cv > 30 else "Bajo"

        narrativa = (
            f"El producto presenta una tendencia {estilo_tendencia} {fuerza} "
            f"(Pendiente: {m:.2f}). Con una variabilidad del {cv:.1f}%, el riesgo de error "
            f"es {riesgo}. Se recomienda ajustar el stock a {prediccion:.0f} unidades "
            f"para el próximo mes, manteniendo un margen de seguridad del "
            f"{'20%' if riesgo == 'Alto' else '5%'} para evitar "
            f"{'desabastecimiento' if m > 0 else 'pérdidas por caducidad'}."
        )

        # 5. GRÁFICO PARA JASPER
        plt.figure(figsize=(6, 4))
        plt.scatter(X, y, color='blue', label='Ventas')
        plt.plot(X, modelo.predict(X), color='red', label='Regresión')
        plt.title('Tendencia de Ventas')
        plt.legend()
        plt.tight_layout()
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close()
        img_64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        return jsonify({
            "ecuacion": f"y = {m:.2f}x + {b:.2f}",
            "tendencia": estilo_tendencia.upper(),
            "prediccion": round(prediccion, 2),
            "grafico_base64": img_64,
            "interpretacion": narrativa
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)