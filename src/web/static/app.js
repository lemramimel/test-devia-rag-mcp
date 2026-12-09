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
  const defilement = document.getElementById("defilement");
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
    defilement.scrollTop = defilement.scrollHeight;
  }

  function ajouterUtilisateur(texte) {
    const article = cloner("tpl-message");
    article.classList.add("justify-end");
    const bulle = article.querySelector(".bulle");
    bulle.classList.add("bg-primary", "text-primary-foreground", "border-transparent");
    const zone = article.querySelector(".texte");
    zone.classList.add("whitespace-pre-wrap");
    zone.textContent = texte;
    article.querySelector(".sources").remove();
    article.querySelector(".trace").remove();
    messages.appendChild(article);
    defiler();
  }

  // Rendu des blocs Markdown envoyés par le serveur : uniquement des nœuds DOM et du texte.
  const LIEN_SUR = /^(https?:\/\/|mailto:)/i;

  function rendreInline(noeuds, parent) {
    for (const n of noeuds || []) {
      if (n.t === "b" || n.t === "i" || n.t === "code") {
        const el = document.createElement(n.t === "b" ? "strong" : n.t === "i" ? "em" : "code");
        if (n.t === "code") el.className = "rounded bg-muted px-1 py-0.5 font-mono text-xs";
        el.textContent = n.v;
        parent.appendChild(el);
      } else if (n.t === "a" && LIEN_SUR.test(n.href)) {
        const a = document.createElement("a");
        a.className = "underline underline-offset-2";
        a.href = n.href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = n.v;
        parent.appendChild(a);
      } else {
        parent.appendChild(document.createTextNode(n.v));
      }
    }
  }

  function rendreBlocs(blocs, repli, conteneur) {
    if (!Array.isArray(blocs) || blocs.length === 0) {
      conteneur.classList.add("whitespace-pre-wrap");
      conteneur.textContent = repli;
      return;
    }
    for (const b of blocs) {
      if (b.type === "ul" || b.type === "ol") {
        const liste = document.createElement(b.type);
        liste.className = "list-decimal space-y-1 pl-5";
        if (b.type === "ul") liste.className = "list-disc space-y-1 pl-5";
        if (b.type === "ol" && b.start) liste.start = b.start;
        for (const item of b.items || []) {
          const li = document.createElement("li");
          rendreInline(item, li);
          liste.appendChild(li);
        }
        conteneur.appendChild(liste);
      } else if (b.type === "code") {
        const pre = document.createElement("pre");
        pre.className = "overflow-x-auto rounded-md bg-muted p-2 font-mono text-xs";
        const code = document.createElement("code");
        code.textContent = b.text;
        pre.appendChild(code);
        conteneur.appendChild(pre);
      } else {
        const p = document.createElement("p");
        p.className = "whitespace-pre-wrap";
        if (b.type === "h") p.className = "font-semibold";
        rendreInline(b.inline, p);
        conteneur.appendChild(p);
      }
    }
  }

  function ajouterReponse(donnees) {
    const article = cloner("tpl-message");
    article.querySelector(".bulle").classList.add("bg-card", "text-card-foreground");
    rendreBlocs(donnees.blocks, donnees.answer, article.querySelector(".texte"));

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
