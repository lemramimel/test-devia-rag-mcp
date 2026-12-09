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
const CLE_CONVERSATION = "transalpes-conversation";
const CLE_BARRE = "transalpes-barre";

function lire(cle) {
  try {
    return localStorage.getItem(cle);
  } catch (e) {
    return null;
  }
}

function ecrire(cle, valeur) {
  try {
    localStorage.setItem(cle, valeur);
  } catch (e) {
    /* préférence non mémorisée */
  }
}

function nouvelIdentifiant() {
  if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
  const octets = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(octets, (b) => b.toString(16).padStart(2, "0")).join("");
}

document.addEventListener("DOMContentLoaded", () => {
  const messages = document.getElementById("messages");
  const defilement = document.getElementById("defilement");
  const accueil = document.getElementById("accueil");
  const formulaire = document.getElementById("formulaire");
  const champ = document.getElementById("question");
  const bouton = document.getElementById("envoyer");
  const barre = document.getElementById("barre");
  const fondBarre = document.getElementById("fond-barre");
  const basculeBarre = document.getElementById("bascule-barre");
  const ouvrirBarre = document.getElementById("ouvrir-barre");
  const boutonNouvelle = document.getElementById("nouvelle");
  const liste = document.getElementById("liste");
  const listeVide = document.getElementById("liste-vide");
  const listeErreur = document.getElementById("liste-erreur");
  const grandEcran = window.matchMedia("(min-width: 768px)");
  let courante = lire(CLE_CONVERSATION) || nouvelIdentifiant();
  let enCours = false;
  let navigation = true; // ouverture d'une conversation en cours : pas d'envoi
  let derniereListe = 0;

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
    bulle.classList.add("bg-primary", "text-primary-foreground");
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
    if (enCours || navigation) return;
    enCours = true;
    bouton.disabled = true;
    champ.value = "";
    ajusterHauteur();
    boutonNouvelle.disabled = true;
    for (const b of document.querySelectorAll(".suggestion")) b.disabled = true;
    const idEnvoi = courante;
    accueil.remove();
    ajouterUtilisateur(question);
    const attente = cloner("tpl-attente");
    messages.appendChild(attente);
    defiler();
    try {
      const reponse = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question, conversation_id: idEnvoi }),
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
        ecrire(CLE_CONVERSATION, idEnvoi);
        chargerListe();
      }
    } catch (e) {
      attente.remove();
      restaurer(question);
      ajouterErreur("Serveur injoignable : vérifiez qu'il est lancé, puis réessayez.");
    } finally {
      enCours = false;
      bouton.disabled = false;
      boutonNouvelle.disabled = false;
      for (const b of document.querySelectorAll(".suggestion")) b.disabled = false;
      champ.focus();
    }
  }

  // --- Conversations (stockées côté serveur) -----------------------------------------------

  async function api(methode, url, corps) {
    const options = { method: methode, headers: {} };
    if (typeof AbortSignal !== "undefined" && AbortSignal.timeout) {
      options.signal = AbortSignal.timeout(15000); // jamais d'attente infinie (hors chat)
    }
    if (corps !== undefined) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(corps);
    }
    let reponse;
    try {
      reponse = await fetch(url, options);
    } catch (e) {
      return { ok: false, statut: 0, donnees: { error: "Serveur injoignable." } };
    }
    let donnees = null;
    if (reponse.status !== 204) {
      try {
        donnees = await reponse.json();
      } catch (e) {
        donnees = null;
      }
    }
    return { ok: reponse.ok, statut: reponse.status, donnees: donnees };
  }

  function messageListe(texte) {
    listeErreur.textContent = texte || "";
    listeErreur.classList.toggle("hidden", !texte);
  }

  function afficherAccueil() {
    messages.replaceChildren(accueil);
    defilement.scrollTop = 0;
  }

  function rendreConversation(conv) {
    messages.replaceChildren();
    for (const m of conv.messages) {
      if (m.role === "user") {
        ajouterUtilisateur(m.content);
      } else {
        ajouterReponse({
          answer: m.content,
          blocks: m.blocks,
          sources: m.sources || [],
          trace: m.trace || [],
        });
      }
    }
    if (conv.messages.length === 0) afficherAccueil();
  }

  function marquerCourante() {
    for (const li of liste.children) {
      if (li.dataset.id === courante) li.setAttribute("aria-current", "true");
      else li.removeAttribute("aria-current");
    }
  }

  function fermerTiroir() {
    if (!grandEcran.matches) appliquerBarre(false);
  }

  async function ouvrir(id) {
    if (enCours || navigation) return;
    navigation = true;
    try {
      await ouvrirSansGarde(id);
    } finally {
      navigation = false;
    }
  }

  async function ouvrirSansGarde(id) {
    const r = await api("GET", "/api/conversations/" + encodeURIComponent(id));
    if (!r.ok) {
      messageListe((r.donnees && r.donnees.error) || "Conversation introuvable.");
      await chargerListe();
      return;
    }
    messageListe("");
    courante = id;
    ecrire(CLE_CONVERSATION, id);
    rendreConversation(r.donnees);
    marquerCourante();
    fermerTiroir();
  }

  function nouvelle() {
    if (enCours || navigation) return;
    reinitialiser();
  }

  function reinitialiser() {
    courante = nouvelIdentifiant();
    ecrire(CLE_CONVERSATION, courante);
    afficherAccueil();
    marquerCourante();
    fermerTiroir();
    champ.focus();
  }

  function editerTitre(li, conv) {
    const bouton = li.querySelector('[data-action="ouvrir"]');
    const champTitre = document.createElement("input");
    champTitre.type = "text";
    champTitre.className = "conv-titre-edition";
    champTitre.maxLength = 80;
    champTitre.value = conv.title;
    champTitre.setAttribute("aria-label", "Nouveau titre");
    bouton.replaceWith(champTitre);
    champTitre.focus();
    champTitre.select();
    let termine = false;
    async function finir(valider) {
      if (termine) return;
      termine = true;
      const titre = champTitre.value.trim();
      if (valider && titre && titre !== conv.title) {
        const r = await api("PATCH", "/api/conversations/" + encodeURIComponent(conv.id), {
          title: titre,
        });
        if (!r.ok) messageListe((r.donnees && r.donnees.error) || "Renommage impossible.");
      }
      chargerListe();
    }
    champTitre.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter") finir(true);
      if (evt.key === "Escape") finir(false);
    });
    champTitre.addEventListener("blur", () => finir(true));
  }

  function confirmerSuppression(bouton, conv) {
    if (bouton.dataset.confirmer === "oui") {
      // Un double clic ne vaut pas confirmation : le second clic doit être délibéré.
      if (Date.now() - Number(bouton.dataset.instant) > 400) supprimer(conv);
      return;
    }
    bouton.dataset.confirmer = "oui";
    bouton.dataset.instant = String(Date.now());
    bouton.setAttribute("aria-label", "Confirmer la suppression");
    bouton.classList.add("text-destructive");
    setTimeout(() => {
      delete bouton.dataset.confirmer;
      bouton.setAttribute("aria-label", "Supprimer la conversation");
      bouton.classList.remove("text-destructive");
    }, 3000);
  }

  async function supprimer(conv) {
    if (navigation) {
      messageListe("Patientez : une conversation est en cours d'ouverture.");
      return;
    }
    if (enCours && conv.id === courante) {
      messageListe("Attendez la fin de la réponse avant de supprimer cette conversation.");
      return;
    }
    navigation = true; // aucun envoi ni ouverture pendant la suppression
    try {
      const r = await api("DELETE", "/api/conversations/" + encodeURIComponent(conv.id));
      if (!r.ok && r.statut !== 404) {
        messageListe((r.donnees && r.donnees.error) || "Suppression impossible.");
        return;
      }
      messageListe("");
      if (conv.id === courante) reinitialiser();
    } finally {
      navigation = false;
    }
    chargerListe();
  }

  function creerElement(conv) {
    const li = cloner("tpl-conversation");
    li.dataset.id = conv.id;
    li.querySelector('[data-action="ouvrir"]').textContent = conv.title;
    li.querySelector('[data-action="ouvrir"]').title = conv.title;
    li.querySelector('[data-action="ouvrir"]').addEventListener("click", () => ouvrir(conv.id));
    li.querySelector('[data-action="renommer"]').addEventListener("click", () =>
      editerTitre(li, conv)
    );
    const suppr = li.querySelector('[data-action="supprimer"]');
    suppr.addEventListener("click", () => confirmerSuppression(suppr, conv));
    return li;
  }

  async function chargerListe() {
    const numero = ++derniereListe;
    const r = await api("GET", "/api/conversations");
    if (numero !== derniereListe) return null; // une réponse plus récente existe
    if (!r.ok || !Array.isArray(r.donnees)) {
      messageListe((r.donnees && r.donnees.error) || "Liste indisponible.");
      return null;
    }
    liste.replaceChildren(...r.donnees.map(creerElement));
    listeVide.classList.toggle("hidden", r.donnees.length > 0);
    marquerCourante();
    return r.donnees;
  }

  // --- Barre latérale : tiroir sur mobile, repliable sur grand écran --------------------------

  function appliquerBarre(ouverte) {
    barre.dataset.ouverte = ouverte ? "true" : "false";
    basculeBarre.setAttribute("aria-expanded", ouverte ? "true" : "false");
    ouvrirBarre.setAttribute("aria-expanded", ouverte ? "true" : "false");
    ouvrirBarre.classList.toggle("hidden", ouverte);
    fondBarre.classList.toggle("hidden", !(ouverte && !grandEcran.matches));
    if (grandEcran.matches) ecrire(CLE_BARRE, ouverte ? "ouverte" : "fermee");
  }

  function barreOuverte() {
    return barre.dataset.ouverte === "true";
  }

  basculeBarre.addEventListener("click", () => {
    appliquerBarre(false);
    ouvrirBarre.focus();
  });
  ouvrirBarre.addEventListener("click", () => {
    appliquerBarre(true);
    basculeBarre.focus();
  });
  fondBarre.addEventListener("click", () => {
    appliquerBarre(false);
    ouvrirBarre.focus();
  });
  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape" && !grandEcran.matches && barreOuverte()) {
      appliquerBarre(false);
      ouvrirBarre.focus();
    }
  });
  grandEcran.addEventListener("change", () => {
    appliquerBarre(grandEcran.matches ? lire(CLE_BARRE) !== "fermee" : false);
  });
  boutonNouvelle.addEventListener("click", nouvelle);

  async function demarrer() {
    appliquerBarre(grandEcran.matches ? lire(CLE_BARRE) !== "fermee" : false);
    try {
      const conversations = await chargerListe();
      // Liste indisponible (null) : on garde la conversation mémorisée sans la réécrire.
      if (Array.isArray(conversations)) {
        if (conversations.some((c) => c.id === courante)) {
          await ouvrirSansGarde(courante);
        } else {
          courante = nouvelIdentifiant();
          ecrire(CLE_CONVERSATION, courante);
        }
      }
    } finally {
      navigation = false; // quoi qu'il arrive, l'envoi redevient possible
    }
  }
  demarrer();

  formulaire.addEventListener("submit", (evt) => {
    evt.preventDefault();
    const question = champ.value.trim();
    if (!question || enCours || navigation) return;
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
