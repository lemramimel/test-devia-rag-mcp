"use strict";

// Thème : appliqué tout de suite (script dans <head>) pour éviter un flash au chargement.
const CLE_THEME = "transalpes-theme";

function themeInitial() {
  let choix = null;
  try {
    choix = localStorage.getItem(CLE_THEME);
  } catch (e) {
    choix = null;
  }
  if (choix === "dark" || choix === "light") return choix;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function appliquerTheme(theme) {
  document.documentElement.classList.toggle("dark", theme === "dark");
}

appliquerTheme(themeInitial());

// Tout texte venu du serveur (réponse du modèle, extraits du corpus, arguments d'outils)
// est non fiable : il n'entre dans la page que par textContent, jamais comme HTML.
function identifiantSession() {
  let id = null;
  try {
    id = sessionStorage.getItem("transalpes-session");
  } catch (e) {
    id = null;
  }
  if (!id) {
    if (window.crypto && crypto.randomUUID) {
      id = crypto.randomUUID();
    } else {
      const octets = crypto.getRandomValues(new Uint8Array(16));
      id = Array.from(octets, (b) => b.toString(16).padStart(2, "0")).join("");
    }
    try {
      sessionStorage.setItem("transalpes-session", id);
    } catch (e) {
      /* stockage indisponible : la session vit le temps de la page */
    }
  }
  return id;
}

document.addEventListener("DOMContentLoaded", () => {
  const messages = document.getElementById("messages");
  const accueil = document.getElementById("accueil");
  const formulaire = document.getElementById("formulaire");
  const champ = document.getElementById("question");
  const bouton = document.getElementById("envoyer");
  const session = identifiantSession();
  let enCours = false;

  document.getElementById("theme").addEventListener("click", () => {
    const suivant = document.documentElement.classList.contains("dark") ? "light" : "dark";
    appliquerTheme(suivant);
    try {
      localStorage.setItem(CLE_THEME, suivant);
    } catch (e) {
      /* préférence non mémorisée */
    }
  });

  function cloner(id) {
    return document.getElementById(id).content.firstElementChild.cloneNode(true);
  }

  function defiler() {
    messages.scrollTop = messages.scrollHeight;
  }

  function ajouterUtilisateur(texte) {
    const article = cloner("tpl-message");
    article.classList.add("justify-end");
    const bulle = article.querySelector(".bulle");
    bulle.classList.add("bg-primary", "text-primary-foreground", "border-transparent");
    article.querySelector(".texte").textContent = texte;
    article.querySelector(".sources").remove();
    article.querySelector(".trace").remove();
    messages.appendChild(article);
    defiler();
  }

  function ajouterReponse(donnees) {
    const article = cloner("tpl-message");
    article.querySelector(".bulle").classList.add("bg-card", "text-card-foreground");
    article.querySelector(".texte").textContent = donnees.answer;

    const sources = article.querySelector(".sources");
    if (donnees.sources.length === 0) {
      sources.remove();
    }
    for (const s of donnees.sources) {
      const li = document.createElement("li");
      li.className = "badge";
      li.textContent = s.file + " › " + s.section;
      sources.appendChild(li);
    }

    const trace = article.querySelector(".trace");
    if (donnees.trace.length === 0) {
      trace.remove();
    } else {
      article.querySelector(".trace-titre").textContent =
        "Routage : " + donnees.trace.length + (donnees.trace.length > 1 ? " outils" : " outil");
      const liste = article.querySelector(".trace-liste");
      for (const t of donnees.trace) {
        const li = document.createElement("li");
        li.className = "rounded-md border bg-muted/50 p-2";
        const entete = document.createElement("div");
        entete.className = "flex flex-wrap items-center gap-2";
        const nom = document.createElement("span");
        nom.className = "font-mono font-medium";
        nom.textContent = t.name;
        const duree = document.createElement("span");
        duree.className = "text-muted-foreground";
        duree.textContent = t.duration_ms + " ms";
        const etat = document.createElement("span");
        etat.className = t.ok ? "badge" : "badge badge-destructive";
        etat.textContent = t.ok ? "ok" : "échec";
        entete.append(nom, duree, etat);
        const args = document.createElement("pre");
        args.className = "mt-1 whitespace-pre-wrap break-words font-mono text-muted-foreground";
        args.textContent = JSON.stringify(t.arguments, null, 2);
        li.append(entete, args);
        if (t.error) {
          const err = document.createElement("p");
          err.className = "mt-1 text-destructive";
          err.textContent = t.error;
          li.appendChild(err);
        }
        liste.appendChild(li);
      }
    }
    messages.appendChild(article);
    defiler();
  }

  function ajouterErreur(texte) {
    const article = cloner("tpl-erreur");
    article.querySelector(".texte").textContent = texte;
    messages.appendChild(article);
    defiler();
  }

  function ajusterHauteur() {
    champ.style.height = "auto";
    champ.style.height = Math.min(champ.scrollHeight, 160) + "px";
  }

  // Après un échec, la question revient dans le champ pour ne pas être retapée.
  function restaurer(question) {
    if (!champ.value) {
      champ.value = question;
      ajusterHauteur();
    }
  }

  async function envoyer(question) {
    if (enCours) return;
    enCours = true;
    bouton.disabled = true;
    champ.value = "";
    ajusterHauteur();
    for (const b of document.querySelectorAll(".suggestion")) b.disabled = true;
    accueil.remove();
    ajouterUtilisateur(question);
    const attente = cloner("tpl-attente");
    messages.appendChild(attente);
    defiler();
    try {
      const reponse = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question, session_id: session }),
      });
      let donnees = null;
      try {
        donnees = await reponse.json();
      } catch (e) {
        donnees = null;
      }
      attente.remove();
      if (!reponse.ok || !donnees) {
        ajouterErreur((donnees && donnees.error) || "Erreur " + reponse.status + " : réessayez.");
        restaurer(question);
      } else {
        ajouterReponse(donnees);
      }
    } catch (e) {
      attente.remove();
      restaurer(question);
      ajouterErreur("Serveur injoignable : vérifiez qu'il est lancé, puis réessayez.");
    } finally {
      enCours = false;
      bouton.disabled = false;
      champ.focus();
    }
  }

  formulaire.addEventListener("submit", (evt) => {
    evt.preventDefault();
    const question = champ.value.trim();
    if (!question || enCours) return;
    envoyer(question);
  });

  champ.addEventListener("keydown", (evt) => {
    if (evt.key === "Enter" && !evt.shiftKey && !evt.isComposing) {
      evt.preventDefault();
      formulaire.requestSubmit();
    }
  });
  champ.addEventListener("input", ajusterHauteur);

  for (const b of document.querySelectorAll(".suggestion")) {
    b.addEventListener("click", () => envoyer(b.textContent));
  }
});
