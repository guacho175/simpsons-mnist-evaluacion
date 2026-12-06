import { env, InferenceSession, Tensor } from "./runtime/ort.wasm.min.mjs";

const lado = 28;
const clases = [
  "Bart Simpson", "Charles Montgomery Burns", "Homer Simpson", "Krusty el Payaso",
  "Lisa Simpson", "Marge Simpson", "Milhouse Van Houten", "Moe Szyslak",
  "Ned Flanders", "Director Skinner",
];
const modelos = [
  { url: "./modelos/modelo-64.onnx", salida: document.querySelector("#predicciones-a") },
  { url: "./modelos/modelo-128.onnx", salida: document.querySelector("#predicciones-b") },
];
const archivo = document.querySelector("#archivo");
const vista = document.querySelector("#vista");
const muestras = document.querySelectorAll(".muestra");
const conversion = document.querySelector("#conversion");
const estado = document.querySelector("#estado");
const porcentaje = new Intl.NumberFormat("es-CL", { style: "percent", maximumFractionDigits: 1 });
const contexto = vista.getContext("2d", { willReadFrequently: true });

env.wasm.numThreads = 1;
env.wasm.wasmPaths = new URL("./runtime/", import.meta.url).href;

class ImagenInvalida extends Error {}

async function preparar(imagen) {
  const cabecera = new Uint8Array(await imagen.slice(0, 12).arrayBuffer());
  const tipo = String.fromCharCode(...cabecera);
  const jpg = cabecera[0] === 255 && cabecera[1] === 216 && cabecera[2] === 255;
  const png = cabecera[0] === 137 && tipo.slice(1, 4) === "PNG";
  const webp = tipo.startsWith("RIFF") && tipo.slice(8, 12) === "WEBP";
  if (!jpg && !png && !webp) throw new ImagenInvalida("Elige un archivo JPG, PNG o WebP.");
  if (imagen.size > 10 * 1024 * 1024) throw new ImagenInvalida("La imagen supera el límite de 10 MB.");
  const bitmap = await createImageBitmap(imagen).catch(() => {
    throw new ImagenInvalida("No se pudo leer la imagen. Prueba con otro archivo.");
  });
  try {
    if (bitmap.width * bitmap.height > 24_000_000) {
      throw new ImagenInvalida("La imagen supera el límite de 24 megapíxeles.");
    }
    contexto.fillStyle = "#fff";
    contexto.fillRect(0, 0, lado, lado);
    contexto.imageSmoothingQuality = "high";
    contexto.drawImage(bitmap, 0, 0, lado, lado);
    const rgba = contexto.getImageData(0, 0, lado, lado).data;
    const rgb = new Float32Array(lado * lado * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
      for (let canal = 0; canal < 3; canal++) rgb[j + canal] = rgba[i + canal] / 255;
    }
    vista.hidden = false;
    return {
      tensor: new Tensor("float32", rgb, [1, lado, lado, 3]),
      dimensiones: [bitmap.width, bitmap.height],
    };
  } finally {
    bitmap.close();
  }
}

async function predecir(modelo, entrada) {
  modelo.sesion ??= InferenceSession.create(modelo.url, { executionProviders: ["wasm"] }).catch(error => {
    modelo.sesion = undefined;
    throw error;
  });
  const sesion = await modelo.sesion;
  const resultado = await sesion.run({ [sesion.inputNames[0]]: entrada });
  const puntajes = resultado[sesion.outputNames[0]].data;
  if (puntajes.length !== clases.length || !puntajes.every(p => Number.isFinite(p) && p >= 0 && p <= 1)) {
    throw new Error("El modelo devolvió puntajes inesperados.");
  }
  return clases.map((nombre, i) => ({ nombre, valor: puntajes[i] }))
    .sort((a, b) => b.valor - a.valor).slice(0, 3);
}

async function analizar(obtenerImagen, seleccion) {
  archivo.disabled = true;
  for (const muestra of muestras) {
    muestra.disabled = true;
    muestra.setAttribute("aria-pressed", String(muestra === seleccion));
  }
  conversion.hidden = true;
  vista.hidden = true;
  modelos.forEach(modelo => modelo.salida.replaceChildren());
  try {
    estado.textContent = "Preparando la imagen…";
    const imagen = await obtenerImagen();
    const { tensor, dimensiones } = await preparar(imagen);
    conversion.textContent = dimensiones.join(" × ") + " → 28 × 28 px · RGB normalizado";
    conversion.hidden = false;
    estado.textContent = "Calculando las predicciones…";
    const resultados = await Promise.all(modelos.map(modelo => predecir(modelo, tensor)));
    modelos.forEach((modelo, i) => {
      modelo.salida.replaceChildren(...resultados[i].map(({ nombre, valor }) => {
        const fila = document.createElement("li");
        fila.textContent = nombre + " · " + porcentaje.format(valor);
        const medidor = document.createElement("meter");
        medidor.max = 1;
        medidor.value = valor;
        medidor.setAttribute("aria-label", "Puntaje de " + nombre);
        fila.append(medidor);
        return fila;
      }));
    });
    estado.textContent = "Predicciones listas en ambos modelos.";
  } catch (error) {
    estado.textContent = error instanceof ImagenInvalida
      ? error.message : "No se pudo completar la comparación. Intenta otra vez.";
  } finally {
    archivo.disabled = false;
    archivo.value = "";
    for (const muestra of muestras) muestra.disabled = false;
  }
}

archivo.addEventListener("change", () => {
  const imagen = archivo.files[0];
  if (imagen) analizar(() => imagen);
});

for (const muestra of muestras) {
  muestra.addEventListener("click", () => {
    analizar(async () => {
      const respuesta = await fetch(muestra.dataset.imagen);
      if (!respuesta.ok) throw new ImagenInvalida("No se pudo abrir el ejemplo. Prueba con otro.");
      return respuesta.blob();
    }, muestra);
  });
}
