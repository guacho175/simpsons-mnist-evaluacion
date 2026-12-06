"""Exporta los dos modelos Keras de la EVA 1 y verifica la paridad en ONNX."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
import tf2onnx


def exportar(origen: Path, destino: Path) -> None:
    modelo = tf.keras.models.load_model(origen, compile=False)
    firma = [tf.TensorSpec([1, 28, 28, 3], tf.float32, name="imagen")]

    @tf.function(input_signature=firma, autograph=False)
    def inferir(imagen):
        return modelo(imagen, training=False)

    tf2onnx.convert.from_function(
        inferir, input_signature=firma, opset=17, output_path=str(destino)
    )
    onnx.checker.check_model(str(destino))
    sesion = ort.InferenceSession(str(destino), providers=["CPUExecutionProvider"])
    for entrada in np.random.default_rng(7).random((5, 1, 28, 28, 3), dtype=np.float32):
        esperado = modelo(entrada, training=False).numpy()
        obtenido = sesion.run(None, {"imagen": entrada})[0]
        np.testing.assert_allclose(obtenido, esperado, atol=1e-5)
        if esperado.argmax() != obtenido.argmax():
            raise ValueError(f"Cambió la clase principal de {origen.name}")
    print(f"{destino.name}: paridad verificada en cinco tensores RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidencias", type=Path, help="Carpeta de salida del notebook")
    parser.add_argument("destino", type=Path)
    args = parser.parse_args()
    args.destino.mkdir(parents=True, exist_ok=True)
    for nombre, salida in (("modelo_A_64.keras", "modelo-64.onnx"), ("modelo_B_128.keras", "modelo-128.onnx")):
        exportar(args.evidencias / nombre, args.destino / salida)


if __name__ == "__main__":
    main()
