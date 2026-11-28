// Copie este arquivo, na mesma pasta, com o nome  segredos.h  e preencha os valores.
// NUNCA compartilhe o segredos.h (nem cole o conteúdo em conversa, e-mail ou zip).
//
// Não use aspas (") nem barra invertida (\) no e-mail ou nas senhas.
#pragma once

// Rede Wi-Fi de 2,4 GHz (o ESP32 não conecta em 5 GHz nem em rede com página de login).
#define WIFI_SSID "NOME_DA_REDE_2_4GHZ"
#define WIFI_SENHA "SENHA_DO_WIFI"

// Firebase: console > Configurações do projeto (engrenagem) > Geral > "Chave de API da Web".
#define FIREBASE_API_KEY "COLE_A_CHAVE_DE_API_DA_WEB"

// Usuário criado em Authentication > Usuários (e-mail/senha só para o ESP32).
#define FIREBASE_EMAIL "email_do_usuario_do_esp32"
#define FIREBASE_SENHA "senha_do_usuario_do_esp32"

// Endereço do Realtime Database, sem "https://" e sem a barra no final.
#define FIREBASE_HOST "will-ia-680e0-default-rtdb.firebaseio.com"
