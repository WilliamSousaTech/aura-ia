// Teste de interface da página web/index.html (Chrome sem tela + servidor de mentira).
// Uso: python tests/web/mock_servidor.py 8765   (num terminal)
//      node tests/web/teste_pagina.js           (em outro; precisa de: npm i puppeteer-core)
// Variável CHROME_PATH aponta o Chrome/Chromium (padrão: /usr/bin/google-chrome).
const puppeteer = require("puppeteer-core");
const http = require("http");
const path = require("path");
const os = require("os");
const fs = require("fs");
const { pathToFileURL } = require("url");
const PAGINA = path.resolve(__dirname, "..", "..", "web", "index.html");
const SAIDA = fs.mkdtempSync(path.join(os.tmpdir(), "capturas_web_"));

const BASE = "http://127.0.0.1:8765";
let falhas = 0, total = 0;
function ok(cond, nome, extra) {
  total++;
  if (cond) console.log("  ok   " + nome);
  else { falhas++; console.log("  FALHA " + nome + (extra !== undefined ? "  -> " + JSON.stringify(extra) : "")); }
}
function postar(caminho, corpo) {
  return new Promise((res, rej) => {
    const dados = JSON.stringify(corpo);
    const r = http.request(BASE + caminho, { method: "POST", headers: { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(dados) } },
      (resp) => { let b = ""; resp.on("data", (c) => (b += c)); resp.on("end", () => res(b)); });
    r.on("error", rej); r.end(dados);
  });
}
function chamadas() {
  return new Promise((res) => http.get(BASE + "/__chamadas", (r) => { let b = ""; r.on("data", (c) => (b += c)); r.on("end", () => res(JSON.parse(b))); }));
}
const espera = (ms) => new Promise((r) => setTimeout(r, ms));

const FAKE_REC = `
(() => {
  window.__rec = { iniciou: 0, abortou: 0 };
  class FakeRec {
    start() { window.__rec.iniciou++; window.__rec.atual = this; }
    abort() { window.__rec.abortou++; this.onend && this.onend(); }
    // helpers do teste
    __dizer(texto, final) {
      const r = [{ transcript: texto }]; r.isFinal = final;
      this.onresult && this.onresult({ resultIndex: 0, results: [r] });
    }
    __terminar() { this.onend && this.onend(); }
    __erro(c) { this.onerror && this.onerror({ error: c }); this.onend && this.onend(); }
  }
  window.webkitSpeechRecognition = FakeRec;
  window.SpeechRecognition = FakeRec;
})();`;
const FAKE_TTS = `
(() => {
  window.__falas = [];
  const ss = window.speechSynthesis;
  ss.speak = (u) => window.__falas.push({ texto: u.text, lang: u.lang });
  ss.cancel = () => { window.__cancelou = (window.__cancelou || 0) + 1; };
})();`;

async function nova(browser, { w = 390, h = 844, escuro = false, pre = [], url = BASE + "/" } = {}) {
  const page = await browser.newPage();
  await page.setViewport({ width: w, height: h, deviceScaleFactor: 2, isMobile: w < 600, hasTouch: w < 600 });
  await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: escuro ? "dark" : "light" }]);
  const erros = [];
  page.on("pageerror", (e) => erros.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") erros.push(m.text()); });
  for (const s of pre) await page.evaluateOnNewDocument(s);
  await page.goto(url, { waitUntil: "networkidle0" });
  page.__erros = erros;
  return page;
}
const texto = (page, sel) => page.$eval(sel, (e) => e.textContent);
const contar = (page, sel) => page.$$eval(sel, (l) => l.length);

(async () => {
  const browser = await puppeteer.launch({ executablePath: process.env.CHROME_PATH || "/usr/bin/google-chrome", headless: "new", args: ["--no-sandbox", "--disable-gpu"] });

  console.log("1. Carga normal (servidor ok)");
  await postar("/__modo", { modo: "normal" });
  let p = await nova(browser, { pre: [FAKE_REC, FAKE_TTS] });
  ok((await texto(p, "#status")) === "Conectado", "status Conectado", await texto(p, "#status"));
  ok((await texto(p, "#v-temp")) === "27,4 °C", "temperatura com vírgula", await texto(p, "#v-temp"));
  ok((await texto(p, "#v-umid")) === "52 %", "umidade", await texto(p, "#v-umid"));
  ok((await texto(p, "#v-luz")) === "fraca", "luz fraca (ldr 0)", await texto(p, "#v-luz"));
  ok((await texto(p, "#resumo-dia")).includes("Faculdade") && (await texto(p, "#resumo-dia")).includes("4 h 30 min"), "resumo do dia", await texto(p, "#resumo-dia"));
  ok((await contar(p, "#chips .chip")) === 9, "9 chips de atividade");
  ok((await p.$eval("#chips .chip[data-slug=faculdade]", (b) => b.getAttribute("aria-pressed"))) === "true", "chip da atividade atual marcado");
  ok((await contar(p, "#trilho .seg")) === 7, "7 segmentos na linha do dia");
  const marca = await p.$eval("#marca", (e) => ({ oculto: e.hidden, left: e.style.left }));
  ok(!marca.oculto && Math.abs(parseFloat(marca.left) - (15.5 / 24 * 100)) < 0.1, "marca em 15:30", marca);
  ok((await p.$eval("#faixa-demo", (e) => e.hidden)) === true, "faixa de demonstração oculta em modo real");
  ok((await texto(p, "#frescor")).startsWith("Leitura de há 20 s"), "frescor", await texto(p, "#frescor"));
  await p.screenshot({ path: SAIDA + "/s1_claro.png" });

  console.log("2. Pergunta por sugestão");
  await p.click(".sug");
  await p.waitForSelector(".msg.ia:not(.espera)");
  ok((await contar(p, ".msg.eu")) === 1, "mensagem do usuário aparece");
  ok((await p.$eval(".msg.ia p", (e) => e.textContent)) === "Está quente: 27,4 °C. Beba água.", "resposta aparece");
  const meta = await p.$eval(".msg.ia small", (e) => e.textContent);
  ok(meta.includes("provisória") && meta.includes("±2"), "meta mostra origem provisória e incerteza", meta);
  ok((await p.$eval("#sugestoes", (e) => e.hidden)) === true, "sugestões somem depois da 1ª pergunta");
  ok((await p.evaluate(() => window.__falas)).length === 1 && (await p.evaluate(() => window.__falas[0].lang)) === "pt-BR", "resposta falada em pt-BR");
  let ch = await chamadas();
  ok(ch.some((c) => c.caminho === "/perguntar" && c.corpo.texto === "Como está o ambiente?"), "POST /perguntar com o texto", ch);
  await p.screenshot({ path: SAIDA + "/s2_conversa_claro.png" });

  console.log("3. Digitar, Enter, vazio, voz desligada");
  await p.type("#texto", "   ");
  await p.keyboard.press("Enter");
  await espera(200);
  ok((await contar(p, ".msg.eu")) === 1, "texto só com espaços não envia");
  await p.click("#voz");
  await p.type("#texto", "Qual a umidade?");
  await p.keyboard.press("Enter");
  await p.waitForFunction(() => document.querySelectorAll(".msg.ia:not(.espera)").length === 2);
  ok((await p.$eval("#texto", (e) => e.value)) === "", "caixa limpa depois de enviar");
  ok((await p.evaluate(() => window.__falas)).length === 1, "com a voz desligada não fala");
  ok((await p.evaluate(() => localStorage.getItem("voz"))) === "0", "preferência de voz guardada");
  await p.close();

  console.log("4. XSS: resposta com HTML");
  await postar("/__modo", { modo: "xss" });
  p = await nova(browser, { pre: [FAKE_TTS] });
  await p.click(".sug");
  await p.waitForSelector(".msg.ia:not(.espera)");
  ok(!(await p.evaluate(() => window.__xss)), "script/onerror não executou");
  ok((await p.$eval(".msg.ia p", (e) => e.textContent)).includes("<img src=x"), "HTML aparece como texto");
  ok((await contar(p, ".msg.ia img, .msg.ia b, .msg.ia script")) === 0, "nenhum elemento injetado");
  await p.close();

  console.log("5. Falha em /perguntar");
  await postar("/__modo", { modo: "falha" });
  p = await nova(browser, { pre: [FAKE_TTS] });
  await p.click(".sug");
  await p.waitForSelector(".msg.sistema.erro");
  const msgErro = await p.$eval(".msg.sistema.erro p", (e) => e.textContent);
  ok(msgErro.includes("Modelo indisponível."), "mostra o detalhe do servidor", msgErro);
  ok((await p.$eval("#texto", (e) => e.value)) === "Como está o ambiente?", "pergunta volta para a caixa");
  ok((await contar(p, ".msg.espera")) === 0, "indicador de espera removido");
  ok((await p.$eval("#enviar", (e) => e.disabled)) === false, "botão enviar liberado");
  await p.close();

  console.log("6. Resposta vazia do servidor");
  await postar("/__modo", { modo: "sem_texto" });
  p = await nova(browser, { pre: [FAKE_TTS] });
  await p.click(".sug");
  await p.waitForSelector(".msg.ia:not(.espera)");
  ok((await p.$eval(".msg.ia p", (e) => e.textContent)).startsWith("Não consegui montar"), "texto de segurança para resposta vazia");
  await p.close();

  console.log("7. Envio duplo durante a espera");
  await postar("/__modo", { modo: "lento" });
  p = await nova(browser, { pre: [FAKE_TTS] });
  await p.type("#texto", "Primeira");
  await p.keyboard.press("Enter");
  await p.type("#texto", "Segunda");
  await p.keyboard.press("Enter");
  await p.waitForSelector(".msg.ia:not(.espera)", { timeout: 5000 });
  await espera(300);
  ch = (await chamadas()).filter((c) => c.caminho === "/perguntar");
  ok(ch.length === 1, "só 1 POST /perguntar", ch);
  ok((await p.$eval("#texto", (e) => e.value)) === "Segunda", "2ª pergunta digitada durante a espera fica na caixa (não se perde)", await p.$eval("#texto", (e) => e.value));
  await p.keyboard.press("Enter");
  await p.waitForFunction(() => document.querySelectorAll(".msg.ia:not(.espera)").length === 2, { timeout: 6000 });
  ok((await chamadas()).filter((c) => c.caminho === "/perguntar").length === 2, "depois da resposta, a 2ª pergunta pode ser enviada");
  await p.close();

  console.log("8. Atividade (chip)");
  await postar("/__modo", { modo: "normal" });
  p = await nova(browser);
  await p.click("#chips .chip[data-slug=academia]");
  await p.waitForFunction(() => document.querySelector("#chips .chip[data-slug=academia]").getAttribute("aria-pressed") === "true");
  ch = await chamadas();
  ok(ch.some((c) => c.caminho === "/atividade" && c.corpo.atividade === "academia"), "POST /atividade", ch);
  ok((await texto(p, "#resumo-dia")).includes("(você avisou)"), "resumo mostra 'você avisou'", await texto(p, "#resumo-dia"));
  ok((await p.$eval("#chips .chip[data-slug=faculdade]", (b) => b.getAttribute("aria-pressed"))) === "false", "chip anterior desmarcado");
  ok((await p.$eval("#aviso", (e) => e.textContent)) === "Anotado: Academia.", "toast", await p.$eval("#aviso", (e) => e.textContent));
  await p.close();

  console.log("9. Falha em /atividade");
  await postar("/__modo", { modo: "falha" });
  p = await nova(browser);
  await p.click("#chips .chip[data-slug=estudo]");
  await p.waitForFunction(() => document.querySelector("#aviso").textContent.startsWith("Não consegui anotar"));
  ok((await p.$eval("#aviso", (e) => e.className)).includes("erro"), "toast de erro");
  ok((await p.$$eval("#chips .chip", (l) => l.every((b) => !b.disabled))), "chips liberados depois do erro");
  ok((await p.$eval("#chips .chip[data-slug=estudo]", (b) => b.getAttribute("aria-pressed"))) === "false", "chip não ficou marcado");
  await p.close();

  console.log("10. Leitura antiga / sem leitura / campos nulos / sem rotina");
  for (const [modo, checa] of [
    ["velho", async (q) => { const f = await q.$eval("#frescor", (e) => ({ t: e.textContent, c: e.className })); ok(f.t.includes("3 h") && f.c.includes("velho"), "aviso de leitura antiga", f); }],
    ["sem_leitura", async (q) => { ok((await texto(q, "#frescor")).startsWith("Ainda não chegou"), "aviso de nenhuma leitura"); ok((await texto(q, "#v-temp")) === "--", "temperatura --"); }],
    ["lacunas", async (q) => { ok((await texto(q, "#v-temp")) === "--" && (await texto(q, "#v-umid")) === "--" && (await texto(q, "#v-luz")) === "--", "campos nulos viram --"); }],
    ["vazio", async (q) => { ok((await contar(q, "#trilho .seg")) === 0 && (await texto(q, "#status")) === "Conectado", "sem blocos: página funciona"); }],
  ]) {
    await postar("/__modo", { modo });
    const q = await nova(browser);
    await checa(q);
    ok(q.__erros.length === 0, "[" + modo + "] sem erros no console", q.__erros);
    await q.close();
  }

  console.log("11. /estado falha");
  await postar("/__modo", { modo: "falha_estado" });
  p = await nova(browser);
  ok((await p.$eval("#status", (e) => e.className.includes("erro") && e.textContent === "Firebase fora do ar.")), "status mostra o erro do servidor", await texto(p, "#status"));
  await p.close();

  console.log("12. Microfone simulado (contexto seguro)");
  await postar("/__modo", { modo: "normal" });
  p = await nova(browser, { pre: [FAKE_REC, FAKE_TTS] });
  ok((await p.$eval("#mic", (e) => e.disabled)) === false, "microfone habilitado em localhost");
  await p.click("#mic");
  ok((await p.evaluate(() => window.__rec.iniciou)) === 1, "start() chamado");
  ok((await p.$eval("#mic", (e) => e.getAttribute("aria-pressed"))) === "true" && (await p.$eval("#texto", (e) => e.placeholder)) === "Estou ouvindo…", "estado 'ouvindo'");
  await p.evaluate(() => window.__rec.atual.__dizer("está calor", false));
  ok((await p.$eval("#texto", (e) => e.value)) === "está calor", "texto parcial aparece na caixa");
  await p.evaluate(() => { window.__rec.atual.__dizer("está calor hoje", true); window.__rec.atual.__terminar(); });
  await p.waitForSelector(".msg.ia:not(.espera)");
  ch = await chamadas();
  ok(ch.some((c) => c.caminho === "/perguntar" && c.corpo.texto === "está calor hoje"), "fala final enviada automaticamente", ch);
  ok((await p.$eval("#mic", (e) => e.getAttribute("aria-pressed"))) === "false", "microfone volta ao normal");
  // cancelar
  await p.click("#mic");
  await p.evaluate(() => window.__rec.atual.__dizer("deixa pra lá", false));
  await p.click("#mic");
  await espera(200);
  ok((await p.$eval("#texto", (e) => e.value)) === "" && (await contar(p, ".msg.eu")) === 1, "tocar de novo cancela sem enviar");
  // ditado que termina enquanto o servidor ainda responde: o texto não pode sumir
  await postar("/__modo", { modo: "lento" });
  await p.type("#texto", "pergunta lenta");
  await p.keyboard.press("Enter");
  await p.click("#mic");
  await p.evaluate(() => { window.__rec.atual.__dizer("outra coisa", true); window.__rec.atual.__terminar(); });
  ok((await p.$eval("#texto", (e) => e.value)) === "outra coisa", "ditado durante a espera fica na caixa", await p.$eval("#texto", (e) => e.value));
  await p.waitForFunction(() => document.querySelectorAll(".msg.ia:not(.espera)").length === 2, { timeout: 6000 });
  await postar("/__modo", { modo: "normal" });
  await p.$eval("#texto", (e) => { e.value = ""; });
  // erro de permissão
  await p.click("#mic");
  await p.evaluate(() => window.__rec.atual.__erro("not-allowed"));
  await p.waitForFunction(() => document.querySelector("#aviso").textContent.length > 0);
  ok((await p.$eval("#aviso", (e) => e.textContent)).includes("Permita o uso do microfone"), "mensagem de permissão negada", await p.$eval("#aviso", (e) => e.textContent));
  ok((await contar(p, ".msg.eu")) === 2, "erro de microfone não envia nada");
  await p.close();

  console.log("13. Sem contexto seguro: microfone desabilitado com explicação");
  p = await nova(browser, { pre: [FAKE_REC, "Object.defineProperty(window,'isSecureContext',{value:false})"] });
  ok((await p.$eval("#mic", (e) => e.disabled)) === true, "botão do microfone desabilitado");
  ok((await p.$eval("#dica-mic", (e) => !e.hidden && e.textContent.includes("HTTPS"))), "dica menciona HTTPS");
  await p.close();
  p = await nova(browser, { pre: ["delete window.webkitSpeechRecognition; delete window.SpeechRecognition;"] });
  ok((await p.$eval("#dica-mic", (e) => e.textContent.includes("não tem reconhecimento"))), "navegador sem reconhecimento: dica correta", await texto(p, "#dica-mic"));
  await p.close();

  console.log("14. Demonstração (file://)");
  p = await nova(browser, { url: pathToFileURL(PAGINA).href, pre: [FAKE_TTS] });
  ok((await p.$eval("#faixa-demo", (e) => e.hidden)) === false, "faixa de demonstração visível");
  ok((await texto(p, "#status")) === "Demonstração", "status Demonstração", await texto(p, "#status"));
  ok((await texto(p, "#frescor")).includes("demonstração"), "frescor marca valores de exemplo", await texto(p, "#frescor"));
  await p.click(".sug");
  await p.waitForSelector(".msg.ia:not(.espera)");
  const dm = await p.$eval(".msg.ia small", (e) => e.textContent);
  ok(dm.includes("não é a IA"), "resposta da demonstração é rotulada", dm);
  ok(p.__erros.length === 0, "sem erros no console", p.__erros);
  await p.screenshot({ path: SAIDA + "/s3_demo_claro.png" });
  await p.close();

  console.log("15. Capturas: escuro, telas pequenas e desktop");
  await postar("/__modo", { modo: "normal" });
  p = await nova(browser, { escuro: true, pre: [FAKE_TTS] });
  await p.click(".sug");
  await p.waitForSelector(".msg.ia:not(.espera)");
  await p.screenshot({ path: SAIDA + "/s4_conversa_escuro.png" });
  const rolagemX = await p.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth);
  ok(!rolagemX, "sem rolagem horizontal em 390 px");
  await p.close();
  p = await nova(browser, { w: 320, h: 568, pre: [FAKE_TTS] });
  ok(!(await p.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth)), "sem rolagem horizontal em 320 px");
  await p.screenshot({ path: SAIDA + "/s5_320.png" });
  await p.close();
  p = await nova(browser, { w: 1280, h: 800, pre: [FAKE_TTS] });
  await p.screenshot({ path: SAIDA + "/s6_desktop.png" });
  await p.close();

  await browser.close();
  console.log("\nCapturas de tela em " + SAIDA);
  console.log("\n" + (total - falhas) + "/" + total + " verificações ok");
  process.exit(falhas ? 1 : 0);
})().catch((e) => { console.error("ERRO NO TESTE:", e); process.exit(2); });
