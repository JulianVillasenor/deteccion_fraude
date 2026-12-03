const degreeControl = document.querySelector("#degree");
const degreeValue = document.querySelector("#degreeValue");
const monomialCount = document.querySelector("#monomialCount");
const degreeInsight = document.querySelector("#degreeInsight");
const kernelImage = document.querySelector("#kernelImage");

const insights = {
  2: "Grado 2: una frontera suave con seis términos polinomiales.",
  3: "Grado 3: aparecen interacciones cúbicas y mayor asimetría.",
  4: "Grado 4: la frontera puede adaptarse a curvaturas más locales.",
  5: "Grado 5: aumenta la flexibilidad y también la sensibilidad al entrenamiento.",
  6: "Grado 6: la matriz de momentos crece a 28 dimensiones.",
  7: "Grado 7: una frontera detallada exige revisar estabilidad y generalización.",
  8: "Grado 8: máxima complejidad mostrada; valida cuidadosamente el sobreajuste."
};

function countMonomials(degree) {
  return ((degree + 2) * (degree + 1)) / 2;
}

function updateKernel(degree) {
  const value = Number(degree);
  const nextSource = `../figures/kernel_cd_grado_${value}_interactivo.png`;

  degreeValue.value = value;
  degreeValue.textContent = value;
  monomialCount.textContent = countMonomials(value);
  degreeInsight.textContent = insights[value];
  kernelImage.classList.add("changing");

  const preloader = new Image();
  preloader.onload = () => {
    kernelImage.src = nextSource;
    kernelImage.alt = `Kernel de Christoffel-Darboux interactivo de grado ${value}`;
    kernelImage.classList.remove("changing");
  };
  preloader.onerror = () => {
    degreeInsight.textContent = `No se encontró la figura calculada para el grado ${value}.`;
    kernelImage.classList.remove("changing");
  };
  preloader.src = nextSource;
}

degreeControl?.addEventListener("input", (event) => {
  updateKernel(event.target.value);
});
