/* =====================================================================
   Trick-Taking Arena: languages
   The pages are written in English. When another language is chosen, every
   piece of text is put into it as it reaches the page, before it is painted,
   so nothing else has to know. The English is remembered, which is how the
   language can change in the middle of a hand.

   A line that is not in the list below stays in English: Lang.missed holds
   them. In a pattern, {n} is a number, {w} a name, {x} anything (put into
   Spanish in its turn), and (s) an s that may be there. In the answer, {1} is
   the first of them and {1|mano|manos} picks by its number.
   ===================================================================== */
(() => {
  "use strict";

  const KEY = "trick_arena_lang_v1", LANGS = { en: "English", es: "Español" };
  const read = () => { try { return localStorage.getItem(KEY); } catch { return null; } };
  const keep = (l) => { try { localStorage.setItem(KEY, l); } catch { /* private window: it lasts for this visit */ } };
  const asked = new URLSearchParams(location.search).get("lang");
  if (LANGS[asked]) keep(asked);
  let now = LANGS[asked] ? asked : LANGS[read()] ? read() : /^es\b/i.test(navigator.language || "") ? "es" : "en";

  /* ---- lines that never change: English | Spanish ---- */
  const LINES = `
Trick-Taking Arena|Trick-Taking Arena
Classic Hearts · Trick-Taking Arena|Corazones · Trick-Taking Arena
Universal Arena · Trick-Taking Arena|Universal · Trick-Taking Arena
Classic Hearts|Corazones
Universal|Universal
Game mode|Modo de juego
Sound on|Con sonido
Sound off|Sin sonido
Quick play|Juego rápido
Quick play: on|Juego rápido: sí
Quick play: off|Juego rápido: no
Big animations|Animaciones grandes
Big animations: on|Animaciones grandes: sí
Big animations: off|Animaciones grandes: no
Animations on|Con animaciones
Animations off|Sin animaciones
Theme|Tema
Menu|Menú
Royal Deck|Baraja Real
Hands on the Table|Manos en la Mesa
Opponents|Rivales
Play With Friends|Jugar con amigos
Play with friends|Jugar con amigos
New 100-Pt Match|Nueva partida a 100
Play New 100-Pt Match|Nueva partida a 100
How to play|Cómo se juega
Loading...|Cargando…
Loading WebAssembly SIMD AI (~2.4 MB)...|Cargando a los jugadores…
Passing Phase|Pase de cartas
Hearts Unbroken|Corazones cerrados
Hearts Broken|Corazones abiertos
Hand finished!|¡Mano terminada!
Hand finished|Mano terminada
Your turn: lead 2♣|Tu turno: sal con el 2♣
Your turn|Tu turno
Your bid|Tu apuesta
You take the trick|Te llevas la ronda
You win!|¡Ganas!
Pass submitted! Completing swap...|¡Listo! Cambiando las cartas…
this hand|esta mano
no|sin
Select 3 cards to pass|Elige 3 cartas para pasar
Clear|Borrar
Deal the next hand|Repartir otra mano
Deal Next Hand|Repartir otra mano
Play again|Jugar otra vez
Match Complete|Fin de la partida
Final scores|Puntuación final
Rank|Puesto
Player|Jugador
Points|Puntos
Download Match Log (.json)|Descargar registro (.json)
Review Table|Ver la mesa
Shared Victory!|¡Victoria compartida!
You Win the Match!|¡Ganas la partida!
Play live turn-based Hearts with 1–3 friends over secure WebSockets (works across VPNs, phones, and campus Wi-Fi). Swap any AI seat independently.|Juega a Corazones en vivo con uno a tres amigos, en el computador o en el teléfono. Los bots ocupan los asientos libres.
Your Display Name|Tu nombre
Your name|Tu nombre
Create Room (Host)|Crear una sala
or join a friend's room|o entra a la sala de un amigo
6-letter code (e.g. K7M4P2)|Código de 6 letras (ej.: K7M4P2)
Room code|Código de la sala
Room Code|Código de la sala
Join Room|Entrar
Shareable Room Link (send to friends)|Enlace de la sala (envíalo a tus amigos)
Copy Link|Copiar enlace
Copied|Copiado
Copy failed|No se pudo copiar
Table Seats (empty seats use your selected AI bot)|Asientos (los bots ocupan los libres)
Leave Room|Salir de la sala
Close Room|Cerrar la sala
Start 100-Pt Match|Empezar partida a 100
Restart 100-Pt Match|Reiniciar partida a 100
Close|Cerrar
Host|Anfitrión
Guest|Invitado
Friend|Amigo
Bot|Bot
Connected|Conectado
Offline|Sin conexión
Replace w/ Bot|Poner un bot
Creating P2P room...|Creando la sala…
Connecting to Host...|Conectando con el anfitrión…
Returned to Solo mode.|De vuelta al juego en solitario.
Connecting to secure WebSocket relay...|Conectando…
Could not reach any WebSocket relay server.|No se pudo conectar con el servidor.
Could not connect to multiplayer relay|No se pudo conectar con el servidor.
Please enter a valid room code.|Escribe un código de sala válido.
Enter a valid room code|Escribe un código de sala válido
Host closed the room.|El anfitrión cerró la sala.
The host closed the room.|El anfitrión cerró la sala.
Join rejected|No te dejaron entrar
Relay error|Error de conexión
You|Tú
West|Oeste
North|Norte
East|Este
South|Sur
your side|tu equipo
their side|su equipo
either side|cualquier equipo
a side|un equipo
someone|alguien
anyone|cualquiera
the swap|el cambio
Clubs|Tréboles
Diamonds|Diamantes
Spades|Picas
Hearts|Corazones
Jack|Jota
Queen|Reina
King|Rey
Ace|As
Aces|ases
Kings|reyes
Queens|reinas
Jacks|jotas

Waking up the players…|Despertando a los jugadores…
Loaded R16 from browser cache...|Los jugadores ya están aquí…
Initializing WebAssembly engine...|Preparando la mesa…
Loading R16 weights into Wasm...|Sentando a los jugadores…
Waiting for R16 Wasm engine to finish loading...|Esperando a que lleguen los jugadores…
Setting the table…|Poniendo la mesa…
Choose a game|Elige un juego
Game setup|Opciones del juego
Scores|Puntos
Build a game|Crear un juego
Random|Al azar
Share|Compartir
New hand|Nueva mano
Card table|Mesa de cartas
Your hand|Tu mano
Scores and rules|Puntos y reglas
Standings|Clasificación
Match end condition|Final de la partida
When the match ends|Cuándo termina la partida
Lowest wins|Gana el menor
Highest wins|Gana el mayor
Seat|Jugador
Hand|Mano
Total|Total
Rules|Reglas
Full Guide|Guía completa
Play Log|Registro
Bots play the last four tricks perfectly|Los bots juegan perfecto las últimas cuatro rondas
Host a table|Abrir una mesa
Join a table|Entrar a una mesa
Play any preset or custom game with|Juega a cualquier juego, conocido o inventado por ti, con
one to three friends|uno a tres amigos
. Bots fill any open seats. Friends join from a link, right in their browser.|. Los bots ocupan los asientos libres. Tus amigos entran con un enlace, sin instalar nada.
Create a room and get the invite link|Crear una sala y obtener el enlace
Enter the 6-letter room code shared by the host. You'll take an open seat automatically.|Escribe el código de 6 letras que te dio el anfitrión. Te sentarás en un asiento libre.
Join Table|Entrar a la mesa
Copy Invite Link|Copiar invitación
Open seats are automatically played by R16 AI bots. In 2v2 games, Seats 1 & 3 are partners.|Los bots juegan en los asientos libres. En los juegos de 2 contra 2, los asientos 1 y 3 son pareja.
Deal Hand Now|Repartir ya
Deal Fresh Hand|Repartir de nuevo
Start Game|Empezar
Team 1|Equipo 1
Team 2|Equipo 2
Swap to Bot|Poner un bot
Bot Takeover|Que siga un bot
Make Partner|Hacer pareja
The game so far|El juego hasta ahora
Your game|Tu juego
What scores|Qué puntúa
How it ends|Cómo termina
Parts of the game|Partes del juego
Start|Inicio
Deal|Mesa
Play|Juego
Bonus|Extras
Ending|Final
Check|Repaso
Pick a game|Elige un juego
Your games|Tus juegos
Start from a game you know|Parte de un juego conocido
Who’s playing?|¿Quiénes juegan?
Players|Jugadores
Who plays|Quiénes juegan
Two|Dos
Three|Tres
Four|Cuatro
Two pairs|Dos parejas
Two players|Dos jugadores
Three players|Tres jugadores
Four players|Cuatro jugadores
Two against two|Dos contra dos
Four players, everyone for themselves|Cuatro jugadores, cada uno por su cuenta
Four players, partners sit across|Cuatro jugadores, en parejas enfrentadas
Cards each|Cartas por jugador
From hand to hand|De una mano a otra
Cards from hand to hand|Cartas de una mano a otra
The same number every hand|Las mismas en todas las manos
Always the same|Siempre igual
One card fewer each hand|Una carta menos cada mano
One fewer each hand|Una menos cada mano
Down to four, then back up|Bajar a cuatro y volver a subir
Down, then back up|Bajar y luego subir
Cards to pass before play|Cartas para regalar antes de jugar
None|Ninguno
Pass them|¿A quién?
Pass direction|Hacia dónde se pasan
← Left|← Izquierda
↑ Across|↑ Enfrente
Right →|Derecha →
To the left|A la izquierda
Across the table|Al de enfrente
To the right|A la derecha
Passing from hand to hand|El pase de una mano a otra
Always the same way|Siempre igual
A new way each hand|Distinto cada mano
The same way every hand|Igual en todas las manos
Left, right, across, then keep|Izquierda, derecha, enfrente y sin pase
What wins a trick?|¿Qué gana la ronda?
Trump suit|Palo de triunfo
With every card dealt there is none left to turn up.|Con todas las cartas repartidas, no queda ninguna para destapar.
No trump|Sin triunfo
No Trump|Sin triunfo
Turn a card|Destapar carta
Turn up a card: its suit is trump this hand|Destapar una carta: su palo es triunfo en esta mano
Trump from hand to hand|El triunfo de una mano a otra
Next suit each hand|Otro palo cada mano
The same every hand|El mismo en todas las manos
Clubs, diamonds, spades, hearts, then none|Tréboles, diamantes, picas, corazones y ninguno
Which card beats which|Qué carta gana a cuál
Ace high|El as manda
A, K, Q down to 2|A, K, Q… hasta el 2
Seven high|El siete manda
7, then A, K, Q|7 y luego A, K, Q
Two high|El dos manda
2, 3, 4 up to A|2, 3, 4… hasta el A
Your own|A tu gusto
Your own order|Tu propio orden
Any order you like|El orden que quieras
Best card first. Tap one, then tap where it should go.|La mejor va primero. Toca una carta y luego el lugar donde va.
Card ranking, best first|Orden de las cartas, la mejor primero
Locked suit|Palo cerrado
Nobody can lead it until it has been played.|Nadie puede salir con ese palo hasta que alguien lo haya tirado.
Who leads first|Quién sale primero
After that, whoever wins a trick leads the next.|Después, quien gana una ronda sale en la siguiente.
Players take turns, hand by hand. A card can only lead when all 52 are dealt.|Se turnan, mano a mano. Una carta solo puede abrir si se reparten las 52.
Players take turns|Se turnan
Must trump|Triunfo obligatorio
If you can't follow suit, you have to play a trump.|Si no tienes del palo, te toca jugar un triunfo.
Must overtrump|Hay que subir
And it has to beat any trump already played.|Y tu triunfo tiene que ganarle a los que ya estén en la mesa.
Safe first trick|Primera ronda segura
No penalty cards on the first trick.|Sin cartas de castigo en la primera ronda.
What scores?|¿Qué puntúa?
Points for winning a trick|Puntos por ganar una ronda
Lower|Bajar
Raise|Subir
Points for winning certain cards|Puntos por llevarse ciertas cartas
Pick a value, then tap cards. A suit fills its row, and a rank on top fills its column.|Elige un valor y toca cartas. Un palo llena su fila; un número de arriba, su columna.
Other|Otro
Score like Hearts|Puntuar como en Corazones
Clear all cards|Borrar todas
Shoot the moon|Disparar a la luna
Take every penalty card and the others pay instead.|Llévate todas las cartas malas y pagan los demás.
Anything extra?|¿Algo más?
Extra ways to score|Otras formas de puntuar
Add one|Añade una
Dealer's trap|La trampa del repartidor
The last bidder can't make the bids add up, so someone always misses. Needs a bidding rule.|Quien apuesta al final no puede hacer que las cuentas cuadren, así que alguien siempre falla. Necesita una regla de apuestas.
How does it end?|¿Cómo termina?
The match ends|La partida termina
Right now it never does. Add an ending, or leave it open and stop when you like.|Por ahora, nunca. Añade un final, o déjala abierta y paren cuando quieran.
Any or all|Uno o todos
Any one is enough|Con uno basta
Any one of these is enough|Con que se cumpla uno basta
All must happen|Todos a la vez
All of these must happen|Tienen que cumplirse todos
Add an ending|Añade un final
Who wins the match|Quién gana la partida
Best score|Mejor puntuación
The best score|La mejor puntuación
First to get there|El primero en llegar
Whoever met the ending first|Quien cumplió primero el final
Most hands won|Más manos ganadas
Most tricks|Más rondas
If it's a tie|Si hay empate
Share the win|Comparten la victoria
Play another hand|Jugar otra mano
Play another hand until someone is ahead|Jugar otra mano hasta que alguien se adelante
Roll random rules|Reglas al azar
Surprise me|Sorpréndeme
Next|Siguiente
Deal this game|¡A jugar!
Use this ending|Usar este final
Game Rules & Scoring|Reglas y puntos
Back to the table|Volver a la mesa
Hand Complete — Score Breakdown|Mano terminada
Look at the table|Mirar la mesa
Score breakdown|Ver los puntos
Final standings|Clasificación final
Play a new match|Jugar otra partida
See the results|Ver los resultados
Stay at the table|Seguir en la mesa
Tied! One more hand decides it|¡Empate! Se decide en otra mano
Waiting for the host to deal the next hand|Esperando a que el anfitrión reparta
How many tricks will you win?|¿Cuántas rondas vas a ganar?
You bid first|Apuestas primero
You bid last|Apuestas al final
Not a legal bid|Esa apuesta no vale
no bid yet|sin apuesta
bid|apuesta
Nil|Cero
Dealer: bids last|Repartidor: apuesta al final
Current leader|Va ganando
Trump|Triunfo
The match is a tie|La partida termina en empate
Your side wins the match!|¡Tu equipo gana la partida!
Their side wins the match|Su equipo gana la partida
You win the match!|¡Ganas la partida!
The hand is a tie|La mano termina en empate
Your side wins the hand|Tu equipo gana la mano
Their side wins the hand|Su equipo gana la mano
You win the hand|Ganas la mano
Tricks won / bid|Rondas ganadas / apuesta
Tricks won|Rondas ganadas
Cards and tricks|Cartas y rondas
Cards|Cartas
Points for tricks|Puntos por rondas
Match so far|Total de la partida
Total before this hand|Total antes de esta mano
Every card|Todas las cartas
Every|Cada
of the|de
Card set|Grupo de cartas
Win the last trick|Ganar la última ronda
Last trick|Última ronda
Each trick won|Cada ronda ganada
Bid|Apuesta
No points: erase|Sin puntos: borrar
All four|Los cuatro
Collect a set|Juntar un grupo
Even or odd tricks|Rondas pares o impares
Bid exactly|Apuesta exacta
Bid at least|Apuesta mínima
Remove this rule|Quitar esta regla
Remove this ending|Quitar este final
That is all four. Remove one to add another.|Ya están las cuatro. Quita una para añadir otra.
Up to four, on top of trick and card points.|Hasta cuatro, además de los puntos por rondas y cartas.
Combine up to four.|Combina hasta cuatro.
Number of hands|Número de manos
Reach a score|Llegar a un puntaje
Get far ahead|Sacar ventaja
Hold a place|Mantener un lugar
Win hands|Ganar manos
Win tricks|Ganar rondas
Make bids|Cumplir apuestas
Fall too low|Caer demasiado
Needs a bid from the Bonus section|Necesita una apuesta de la sección Extras
Needs Shoot the moon from the Points section|Necesita Disparar a la luna, en Puntos
Penalty points only go up|Los puntos de castigo solo suben
A blank table|Mesa en blanco
My game|Mi juego
My Custom Game|Mi juego
Custom Game|Juego propio
Shared Custom Game|Juego compartido
As built|Como lo creaste
Choose an ending…|Elegir un final…
Remove|Quitar
Sure?|¿Seguro?
no passing|sin pase
Trump from a turned card|Triunfo por carta destapada
seven high|el siete manda
two high|el dos manda
must overtrump|hay que subir el triunfo
must trump|triunfo obligatorio
safe first trick|primera ronda segura
moon|luna
Your games, or one you know|Tus juegos, o uno conocido
A tie means one more hand|Si hay empate, se juega otra mano
Nothing yet. Give tricks, cards or a bonus some points.|Nada todavía. Dale puntos a las rondas, a las cartas o a un extra.
Classic Favorites|Los clásicos
Bidding & Contracts|Con apuestas
Contract & Bidding|Con apuestas
Wild & Designer Variants|Variantes atrevidas
Omnibus Hearts|Corazones Ómnibus
Spades (Bid & NIL)|Picas (con apuestas)
Oh Hell|Oh Hell
2-Player Oh Hell (Duel)|Oh Hell para dos
Whist (2v2)|Whist (2 contra 2)
Spades (Play-Only)|Picas (sin apuestas)
Reverse Whist (Misère)|Whist al revés
Seven-High (Overtrump)|El Siete Manda
Combo Parity|Combo de Pares
3-Player Designer Sprint|Carrera para tres
Partner Exact Contract|Contrato en pareja
Wild Procedural|Juego al azar
Wild Exact Contract|Al azar: apuesta exacta
Wild Team Exact Bid|Al azar: apuesta exacta en pareja
Wild Team Bid & NIL|Al azar: apuestas en pareja
Wild Solo Bid & NIL|Al azar: apuestas
Wild Misère Trap|Al azar: la trampa
Shareable rule link copied!|¡Enlace del juego copiado!
Rule URL updated — copy from address bar!|Enlace listo: cópialo de la barra de direcciones
Connected! Waiting for the host to deal…|¡Conectado! Esperando a que el anfitrión reparta…
Invite link copied!|¡Invitación copiada!
Left multiplayer room.|Saliste de la sala.
Whoever gets there first wins|Gana el primero en llegar
Most hands won wins|Gana quien gane más manos
Most tricks wins|Gana quien se lleve más rondas
Lowest score wins|Gana la puntuación más baja
Highest score wins|Gana la puntuación más alta
Lowest Score Wins|Gana la puntuación más baja
Highest Score Wins|Gana la puntuación más alta
Goes on until you stop|Sigue hasta que quieras parar
Someone shoots the moon|Alguien dispara a la luna
Nothing scores yet. Give tricks, cards or a bonus some points.|Todavía no puntúa nada. Dale puntos a las rondas, a las cartas o a un extra.
It ends on bids, but nobody bids in this game. Add a bid under Bonuses.|Termina por apuestas, pero en este juego nadie apuesta. Añade una apuesta en Extras.
It ends on shooting the moon. Switch that on under Points.|Termina al disparar a la luna. Actívalo en Puntos.
Nobody can fall below zero here, because the points are all penalties. Use a score instead.|Aquí nadie puede bajar de cero, porque todos los puntos son de castigo. Usa un puntaje.
Whoever takes the most penalties would win. Is that what you want?|Así ganaría quien más castigos se lleve. ¿Seguro que es la idea?
The trump suit moves on every hand: clubs, diamonds, spades, hearts, then none|El triunfo cambia en cada mano: tréboles, diamantes, picas, corazones y ninguno
Passing changes every hand: swap, then keep|El pase cambia en cada mano: intercambio y sin pase
Passing changes every hand: left, right, then keep|El pase cambia en cada mano: izquierda, derecha y sin pase
Passing changes every hand: left, right, across, then keep|El pase cambia en cada mano: izquierda, derecha, enfrente y sin pase

2v2 Teams|por parejas
Solo|cada uno por su cuenta
Trump: Random Card|Triunfo: carta destapada
7-High Ranks|El 7 manda
2-High (Reversed)|El 2 manda
Hold (No Pass)|Sin pase
Pass Left|Pase a la izquierda
Pass Across|Pase al de enfrente
Pass Right|Pase a la derecha
Match end|Fin de la partida
Match end:|Fin de la partida:
Scoring|Puntos
What you can play|Qué puedes jugar
Order of play|Orden del juego
Card play|Cómo se juegan las cartas
Playing cards|Cómo se juegan las cartas
2v2 Teams (Partners sit across)|En parejas enfrentadas
Every player for themselves|Cada uno por su cuenta
Avoid taking penalty cards.|Evita llevarte cartas de castigo.
Avoid taking penalty cards and tricks.|Evita llevarte cartas de castigo y rondas.
Predict your team's combined trick count and hit it exactly.|Predice cuántas rondas ganarán tu pareja y tú, y acierta justo.
Predict how many tricks you will win and hit your bid exactly.|Predice cuántas rondas vas a ganar y acierta justo.
Make at least your team's combined bid (or bid NIL = 0 tricks individually).|Gana al menos las rondas que apostó tu equipo (o apuesta cero: ninguna ronda tú solo).
Win at least your bid (or bid NIL = 0 tricks).|Gana al menos lo que apostaste (o apuesta cero: ninguna ronda).
Work with your across-the-table partner to score the most points.|Haz equipo con quien tienes enfrente y sumen más puntos que nadie.
Bidding order: Rotates clockwise each hand (the 1st bidder also leads Trick 1; the last bidder is the Dealer).|Orden de apuestas: gira en cada mano. Quien apuesta primero sale en la primera ronda; quien apuesta al final es el repartidor.
Opening lead: Rotates clockwise each hand. After each trick, the trick winner leads the next trick.|Salida: gira en cada mano. Después, quien gana una ronda sale en la siguiente.
Card ranking: Standard Ace-high (A > K > Q > J > 10 > … > 2).|Orden de las cartas: el as es la más alta (A > K > Q > J > 10 > … > 2).
Card ranking (Seven-High!): 7 is the HIGHEST card in every suit (7 > A > K > Q > J > 10 > 9 > 8 > 6 > 5 > 4 > 3 > 2).|Orden de las cartas: el 7 es la MÁS ALTA de cada palo (7 > A > K > Q > J > 10 > 9 > 8 > 6 > 5 > 4 > 3 > 2).
Card ranking (Reversed!): 2 is the HIGHEST card in every suit (2 > 3 > 4 > … > K > A).|Orden de las cartas, al revés: el 2 es la MÁS ALTA de cada palo (2 > 3 > 4 > … > K > A).
Card ranking: Custom rank power ordering.|Orden de las cartas: a tu gusto.
Trump suit: Determined each hand by flipping a face-up indicator card from the undealt deck.|Triunfo: en cada mano se destapa una carta del mazo sobrante.
No Trump: Only cards matching the led suit can win the trick.|Sin triunfo: solo gana la ronda una carta del palo de salida.
Follow suit: If you hold any card of the led suit, you must play one.|Seguir el palo: si tienes cartas del palo de salida, debes jugar una.
Safe Trick 1: Penalty cards cannot be played on the very first trick unless you have no other legal cards.|Primera ronda segura: no se pueden jugar cartas de castigo, salvo que no tengas otra.
Standard trick-taking play.|Juego de rondas normal.
Trick 1 is safe — penalty cards cannot be led|La primera ronda es segura: no salgas con cartas de castigo
Trick 1 is safe — penalty cards cannot be played|La primera ronda es segura: sin cartas de castigo
Penalties|Castigos
Tricks|Rondas
Contract|Contrato
Penalty|Castigo
Mult|Multiplica
Moon|Luna
Trick 1 safe|Primera ronda segura
7 is highest card|El 7 es la más alta
2 is highest card|El 2 es la más alta
Trick-Taking|Trick-Taking
Arena|Arena
Endless|Sin fin
Sound on — click to mute|Con sonido: pulsa para silenciar
Sound off — click to unmute|Sin sonido: pulsa para activarlo
Partner|Pareja
Us|Nosotros
Them|Ellos
Trick 1 Lead:|Sale primero:
1st Bid:|Apuesta primero:
Dealer:|Reparte:
Trump:|Triunfo:
from|por el
(indicator|(carta
played|jugó
passed|pasó
. Received|. Recibió
Max^n|Max^n
All yours!|¡Toda tuya!
No returns!|¡Sin devoluciones!
With love!|¡Con cariño!
Own goal!|¡Autogol!
It came back!|¡Volvió solita!
Return to sender|Devuelta al remitente
New to Hearts?|¿Primera vez en Corazones?
Learn it by playing three tricks. It takes about a minute.|Te lo explico en tres rondas. Es un minuto.
Teach me|Enséñame
No, thanks|No, gracias
Skip|Saltar
Play for real|Jugar de verdad
Once more|Otra vez
In Hearts you don’t want points. Every ♥ costs 1, and the Q♠ costs 13. The lowest score wins.|Aquí los puntos son malas noticias. Cada ♥ trae 1, y la chiflota (Q♠) trae 13. Gana quien termine con menos.
First, give three cards to West. High cards win tricks, and tricks bring points, so let go of some of the marked ones.|Regálale tres cartas a Oeste. Las altas, de preferencia: que los puntos se los lleve otro.
East gave you three cards, and one is the Q♠: 13 points! Don’t worry, somebody else is going to take her.|Mira lo que te mandó Este: ¡la chiflota (Q♠) en persona! Calma, ya le encontraremos otro dueño.
Whoever has the 2♣ begins. Here it is West.|Abre quien tenga el 2♣. Esta vez le toca a Oeste.
Clubs were led, so you have to play a club too. Any of yours will do.|Salió trébol, así que toca seguir con trébol. Cualquiera de los tuyos sirve.
The highest club won: East’s A♣. Only the suit that was led can win. The winner leads the next trick.|Cuatro cartas, una ronda. Se la lleva la más alta del palo que abrió: el A♣ de Este. Quien gana abre la siguiente.
A diamond, and you have none. Now you may throw any card you like. Get rid of the Q♠!|Salió diamante y no tienes ni uno. ¡Qué suerte! Así puedes tirar lo que quieras. Adiós, chiflota.
North’s K♦ takes the trick, with your Q♠ in it. 13 points for North, none for you!|Norte gana la ronda con su K♦… y se lleva la chiflota de regalo. 13 puntos. Tú, como si nada.
Spades. The highest one takes the trick, so stay under the J♠ and it can’t be you.|Ahora picas. Juega algo más bajo que la J♠ y que la ronda se la coma Este.
Spades. All of yours are high, so this trick will be yours. It happens to everyone.|Ahora picas, y solo te quedan altas. Esta ronda te la comes tú. Qué se le va a hacer.
West had no spades and threw a heart: 1 point for you. Hearts are open now. Until one is thrown, nobody may lead them.|Oeste no tenía picas y te encajó un corazón: 1 punto para ti. Con eso se abrieron los corazones; antes, nadie podía salir con uno.
West had no spades and threw a heart: 1 point for East. Hearts are open now. Until one is thrown, nobody may lead them.|Oeste no tenía picas y le encajó un corazón a Este: 1 punto. Con eso se abrieron los corazones; antes, nadie podía salir con uno.
One surprise: if you take all the hearts and the Q♠, you shoot the moon. You get 0 and everyone else gets 26.|¿Y si te lo llevas todo? Con todos los corazones y la chiflota, disparas a la luna: tú 0 y los demás 26 cada uno. Solo para valientes.
A hand is 13 tricks. When someone reaches 100 points the match ends, and the lowest score wins. You’re ready!|Cada mano tiene 13 rondas. Cuando alguien llega a 100 puntos, se acabó: gana quien tenga menos. ¿Te animas?
`;

  /* ---- pieces of a sentence that has boxes in it, inside the game builder ---- */
  const PIECES = `
Win at least|Ganar al menos
of the|de
cards I pick|las cartas que elijo
Aces|los ases
Kings|los reyes
Queens|las reinas
Jacks|las jotas
2s|los 2
3s|los 3
4s|los 4
5s|los 5
6s|los 6
7s|los 7
8s|los 8
9s|los 9
10s|los 10
:|:
add|suma
multiply score by|multiplica los puntos por
Win an|Ganar un número
even|par
odd|impar
number of tricks|de rondas
Win the last trick|Ganar la última ronda
Win exactly what you bid:|Ganar justo lo que apostaste:
plus|más
per trick bid. Miss: lose|por ronda apostada. Si fallas, pierdes
for each trick off.|por cada ronda de diferencia.
Reach your bid:|Cumplir la apuesta:
per trick bid. Fall short: lose|por ronda apostada. Si no llegas, pierdes
per trick bid. Extra tricks cost|por ronda apostada. Cada ronda de más cuesta
each. Bid nil: win or lose|puntos. Apostar cero: ganas o pierdes
.|.
Either side|Cualquier equipo
Your side|Tu equipo
Their side|Su equipo
Anyone|Cualquiera
in|en
1st|1.er
2nd|2.º
3rd|3.er
4th|4.º
last|último
place for|lugar durante
hands in a row|manos seguidas
After|Después de
hands|manos
Someone takes|Alguien suma
A side takes|Un equipo suma
penalty points|puntos de castigo
Someone reaches|Alguien llega a
A side reaches|Un equipo llega a
points|puntos
Someone is|Alguien lleva
A side is|Un equipo lleva
points ahead|puntos de ventaja
Someone wins|Alguien gana
A side wins|Un equipo gana
tricks, all hands together|rondas, sumando todas las manos
Someone makes|Alguien cumple
A side makes|Un equipo cumple
bids|apuestas
Someone shoots the moon|Alguien dispara a la luna
A side shoots the moon|Un equipo dispara a la luna
times|veces
Someone falls|Alguien cae
A side falls|Un equipo cae
points below zero|puntos bajo cero
How many hands|Cuántas manos
How many points|Cuántos puntos
How many tricks|Cuántas rondas
How many bids|Cuántas apuestas
How many times|Cuántas veces
Which place|Qué lugar
Who|Quién
How many|Cuántas
Which cards|Qué cartas
Effect|Efecto
Amount|Cantidad
Even or odd|Pares o impares
Points for an exact bid|Puntos por acertar
Points per trick bid|Puntos por ronda apostada
Lost per trick off|Lo que pierdes por ronda de diferencia
Lost per trick bid|Lo que pierdes por ronda apostada
Cost of each extra trick|Lo que cuesta cada ronda de más
Nil value|Valor de apostar cero
`;

  /* ---- lines with something in them that changes ---- */
  const PATTERNS = `
Switch to {x}|Cambiar a {1}
Theme: {x}. Switch to {x}|Tema: {1}. Cambiar a {2}
Hand {n} · first to {n}|Mano {1} · hasta {2}
Hand {n} · trick {n} of {n}|Mano {1} · ronda {2} de {3}
Hand {n} of {n}|Mano {1} de {2}
Hand {n}. Goes on until you stop|Mano {1}. Sigue hasta que quieras parar
To {n} pts|A {1} puntos
{n} Hands|{1} manos
Generated: {x}|Creado: {1}
{n} ms · Max^n|{1} ms · Max^n
({n} ms)|({1} ms)
({n} ms).|({1} ms).
dealt ({x} · {w} bids 1st).|repartida ({1}; apuesta primero: {2}).
dealt ({x}).|repartida ({1}).
Hand {n} complete|Mano {1} terminada
Hand {n}|Mano {1}
Hand #{n}|Mano {1}
Trick {n} of {n}|Ronda {1} de {2}
Passed to {w}:|Pasaste a {1}:
Passed to {w}: {x}|Pasaste a {1}: {2}
Pick 3 cards to give {w}|Elige 3 cartas para {1}
Pick 3 for {w}|Elige 3 para {1}
Pick {n} card(s) to give {w}|Elige {1} {1|carta|cartas} para {2}
Pick {n} for {w}|Elige {1} para {2}
Give them to {w}|Dárselas a {1}
{n} of {n} picked|{1} de {2} elegidas
Pass {n} Cards ({n}/{n})|Pasar {1} cartas ({2}/{3})
You shot the moon!|¡Disparaste a la luna!
{w} shot the moon!|¡{1} disparó a la luna!
🌙 You shot the moon (-26 pts)!|🌙 ¡Disparaste a la luna (−26)!
🌙 You shot the moon (+26 to others)!|🌙 ¡Disparaste a la luna (+26 a los demás)!
🌙 {w} shot the moon (-26 pts)!|🌙 ¡{1} disparó a la luna (−26)!
🌙 {w} shot the moon (+26 to others)!|🌙 ¡{1} disparó a la luna (+26 a los demás)!
{n} hands, first to {n} ends it. Lowest score wins.|{1} {1|mano|manos}; termina cuando alguien llega a {2}. Gana la puntuación más baja.
Pass submitted! Waiting for {x}...|¡Pase listo! Falta {1}…
Waiting for {x}...|Esperando a {1}…
Waiting for {x}|Esperando a {1}
{w} is thinking...|{1} está pensando…
{w} is thinking|{1} está pensando
{w} is bidding|{1} está apostando
{w} takes the trick|{1} se lleva la ronda
You won the last trick|Ganaste la última ronda
{w} won the last trick|{1} ganó la última ronda
For you, {w}!|¡Para ti, {1}!
With love, {w}|Con cariño, {1}
{w} wins the match|{1} gana la partida
{w} win the match|{1} ganan la partida
{w} wins!|¡{1} gana!
{w} win!|¡{1} ganan!
{w} wins the hand|{1} gana la mano
{w} tie the hand|{1} empatan la mano
The match is a tie: {x}|La partida termina en empate: {1}
You lead by {n}|Llevas {1} de ventaja
They lead by {n}|Te llevan {1} de ventaja
{w} leads by {n}|{1} lleva {2} de ventaja
{w} share the lead|{1} van a la par
{w} played {x}|{1} jugó {2}
{n} this hand|{1} esta mano
bid {n}|apuesta {1}
{n} hands played|{1} {1|mano jugada|manos jugadas}
{n} hand played|{1} mano jugada
{n} hands|{1} manos
{n} ms|{1} ms
Room {r} ready — share the invite link!|Sala {1} lista: ¡comparte el enlace!
Room {r} did not respond. {x}|La sala {1} no responde. Revisa el código o pide al anfitrión que la abra.
Room {r}|Sala {1}
Room code: {r}|Código de la sala: {1}
Host · {r}|Anfitrión · {1}
Guest · {r}|Invitado · {1}
Connecting to room {r}...|Conectando con la sala {1}…
Connected to room {r} (Seat {n})|Conectado a la sala {1} (asiento {2})
Connected as Seat {n} — waiting for Host to start the match...|Estás en el asiento {1}. Esperando a que el anfitrión empiece…
Invited to room {r} — enter your name and click Join Room.|Te invitaron a la sala {1}. Escribe tu nombre y pulsa Entrar.
Invited to room {r}. Enter your name to join!|Te invitaron a la sala {1}. ¡Escribe tu nombre para entrar!
Joined room {r}!|¡Entraste a la sala {1}!
Joined room {r} as Seat {n}!|¡Entraste a la sala {1}, asiento {2}!
Moved to Seat {n}|Pasaste al asiento {1}
Timed out connecting to {r}|La conexión tardó demasiado
{r} joined Seat {n}!|¡{1} se sentó en el asiento {2}!
{r} disconnected (click "Bot Takeover" to continue).|{1} se desconectó. Pulsa «Que siga un bot» para continuar.
Seat {n}: {w} ({x})|Asiento {1}: {2} ({3})
Seat {n}: {w}|Asiento {1}: {2}
Seat {n}|Asiento {1}
Swap Seat {n} with Seat {n}|Cambiar el asiento {1} por el {2}
Swap with Seat {n}|Cambiar con el asiento {1}
Swap S{n}|Cambiar por {1}
AI bot for Seat {n}|Bot del asiento {1}
Downloading R16 AI ({n} / {n} MB)...|Llamando a los jugadores ({1} de {2} MB)…
Engine error: {r}|Error: {1}
{x} is dealt, and saved in your games|{1}: repartido y guardado en tus juegos
{x} is dealt|{1}: repartido

Wild {w} Avoidance|Al azar: evita {1:l}
Wild {r}s Combo|Al azar: combo de {1}
Wild {r}-Hunter|Al azar: a la caza del {1}
{x} (2P)|{1} (para 2)
{x} (3P)|{1} (para 3)
{x} (4P)|{1} (para 4)
{x} (4P 2v2)|{1} (2 contra 2)
How to play {x}|Cómo se juega a {1}
{n} cards|{1} cartas
{n} cards each|{1} cartas por jugador
pass {n} left|pase de {1} a la izquierda
pass {n} across|pase de {1} al de enfrente
pass {n} right|pase de {1} a la derecha
your own ranking|tu propio orden
{r} on top|con {1} arriba
{w} are trump|{1} es triunfo
{w} locked|palo cerrado: {1:l}
{r} leads|sale el {1}
{n} per trick|{1} por ronda
{n} restriction(s)|{1} {1|restricción|restricciones}
{n}/trick · {n} pt(s) per hand|{1} por ronda · {2} por mano
trick · {n} pt(s)|ronda · {1} {1|punto|puntos}
tricks · {n} pt(s)|rondas · {1} {1|punto|puntos}
{n} scoring card(s)|{1} {1|carta puntúa|cartas puntúan}
From {n} cards down to {n}, then back up, one a hand|De {1} cartas a {2} y de vuelta, de una en una
One card fewer each hand, from {n} down to {n}, then again|Una carta menos cada mano, de {1} a {2}, y otra vez
{n} cards down to 4 takes {n} hands.|Bajar de {1} cartas a 4 toma {2} manos.
{n} cards down to 4 and back again takes {n} hands.|Bajar de {1} cartas a 4 y volver toma {2} manos.
after {n} hand(s)|después de {1} {1|mano|manos}
when you hold {p} place for {n} hands running|cuando tengas el {1} lugar durante {2} manos seguidas
when you hold {p} place|cuando tengas el {1} lugar
when {w} holds {p} place for {n} hands running|cuando {1} tenga el {2} lugar durante {3} manos seguidas
when {w} holds {p} place|cuando {1} tenga el {2} lugar
when {w} reaches {n} point(s)|cuando {1} llegue a {2} {2|punto|puntos}
when {w} takes {n} penalty point(s)|cuando {1} sume {2} {2|punto|puntos} de castigo
when {w} falls to −{n} points|cuando {1} caiga a −{2} puntos
when {w} is {n} point(s) ahead|cuando {1} lleve {2} {2|punto|puntos} de ventaja
when {w} wins {n} hand(s)|cuando {1} gane {2} {2|mano|manos}
when {w} wins {n} trick(s) in all|cuando {1} gane {2} {2|ronda|rondas} en total
when {w} makes {n} bid(s)|cuando {1} cumpla {2} {2|apuesta|apuestas}
when {w} shoots the moon {n} times|cuando {1} dispare a la luna {2} veces
when {w} shoots the moon|cuando {1} dispare a la luna
Ends {x}|Termina {1}
{w} in {p} place, {n} hands running ({x})|{1} en {2} lugar, {3} manos seguidas ({4})
{w} in {p} place, {n} hands running|{1} en {2} lugar, {3} manos seguidas
{w} in {p} place|{1} en {2} lugar
Nobody can reach {n} points, because nothing here gives any.|Nadie puede llegar a {1} puntos, porque aquí nada los da.
Scores here mostly go down, so {n} points may never come. Add a number of hands too, or use “Fall too low”.|Aquí los puntos casi siempre bajan: puede que nadie llegue nunca a {1}. Añade también un número de manos, o usa «Caer demasiado».
{n} points will take at least {n} hands.|Llegar a {1} puntos tomará al menos {2} manos.
Combine up to four. The faded ones need a bidding bonus or Shoot the moon.|Combina hasta cuatro. Los apagados necesitan una apuesta o Disparar a la luna.
Combine up to four. The faded ones need a bidding bonus.|Combina hasta cuatro. Los apagados necesitan una apuesta.
Combine up to four. The faded ones need Shoot the moon.|Combina hasta cuatro. Los apagados necesitan Disparar a la luna.
Remove {r}|Quitar {1}
Whoever holds the {x}|Quien tenga {1:l}
Now tap where the {r} should go.|Ahora toca donde va {1}.
{r}, number {n} of 13|{1}, número {2} de 13
Every card in {w}|Todas las cartas de {1:l}
{n} points|{1} puntos
{x}: no points|{1}: sin puntos
{x}: {n} points|{1}: {2} puntos
Win at least {n} of the {n} marked cards|Ganar al menos {1} de las {2} cartas marcadas
Win at least {n} of the {n}s|Ganar al menos {1} de los {2}
Win at least {n} of the Aces|Ganar al menos {1} de los ases
Win at least {n} of the Kings|Ganar al menos {1} de los reyes
Win at least {n} of the Queens|Ganar al menos {1} de las reinas
Win at least {n} of the Jacks|Ganar al menos {1} de las jotas
Win at least {n} of the {r}|Ganar al menos {1} de {2}
Set of {n}s|Grupo de {1}
Set of {x}|Grupo de {1}
Win an odd number of tricks|Ganar un número impar de rondas
Win an even number of tricks|Ganar un número par de rondas
Odd tricks|Rondas impares
Even tricks|Rondas pares
Win exactly what you bid: {n}, and {n} per trick bid. Miss: −{n} for each trick off|Ganar justo lo que apostaste: {1}, y {2} por ronda apostada. Si fallas: −{3} por ronda de diferencia
Reach your bid: {n} per trick bid|Cumplir la apuesta: {1} por ronda apostada
Reach your bid: {n} per trick bid, −{n} per extra trick|Cumplir la apuesta: {1} por ronda apostada, −{2} por ronda de más
Fall short: −{n} per trick bid|Si no llegas: −{1} por ronda apostada
Bid nil: ±{n}|Apostar cero: ±{1}
{n} of the|{1} de
{n} bid so far, out of {n}|{1} apostadas de {2}
Not {r}: bids can't add up to {n}|{1} no: las apuestas no pueden sumar {2}
Bids cannot add up to {n}|Las apuestas no pueden sumar {1}
bid {n} of {n}|apuesta {1} de {2}

{n}P 2v2 Teams|{1} jugadores, por parejas
{n}P Solo|{1} jugadores
{n} Tricks|{1} rondas
{n} Players|{1} jugadores
{n} Tricks per hand|{1} rondas por mano
Trump {r} (Ind {r})|Triunfo {1} (por el {2})
Trump: {r} {w}|Triunfo: {1} {2:l}
Trump: {r}|Triunfo: {1}
Pass Left ({n})|Pase de {1} a la izquierda
Pass Across ({n})|Pase de {1} al de enfrente
Pass Right ({n})|Pase de {1} a la derecha
1st Bid: {w}|Apuesta primero: {1}
Dealer: {w}|Reparte: {1}
Trick 1 Lead: {w}|Sale primero: {1}
Avoid penalty cards — or capture all {n} penalty pts to Shoot the Moon.|Evita las cartas de castigo… o llévate los {1} puntos y dispara a la luna.
Avoid winning tricks ({n} penalty pt(s) per trick).|Evita ganar rondas ({1} {1|punto|puntos} de castigo por ronda).
Score the most points across {n} tricks.|Haz más puntos que nadie en {1} rondas.
Passing: Before play starts, everyone simultaneously selects {n} card(s) to pass to the player on your left.|Pase: antes de jugar, todos eligen a la vez {1} {1|carta|cartas} para el jugador de su izquierda.
Passing: Before play starts, everyone simultaneously selects {n} card(s) to pass across to your partner.|Pase: antes de jugar, todos eligen a la vez {1} {1|carta|cartas} para quien tienen enfrente.
Passing: Before play starts, everyone simultaneously selects {n} card(s) to pass to the player on your right.|Pase: antes de jugar, todos eligen a la vez {1} {1|carta|cartas} para el jugador de su derecha.
Screw the Dealer: The last player to bid (Dealer) CANNOT pick a bid that makes total bids equal {n} — someone is guaranteed to miss!|La trampa del repartidor: el último en apostar NO puede hacer que las apuestas sumen {1}. ¡Alguien fallará seguro!
Opening lead: Whoever holds {r} must lead it on Trick 1.|Salida: quien tenga el {1} debe abrir con él la primera ronda.
Card ranking, best first: {r}.|Orden de las cartas, la mejor primero: {1}.
Trump suit: {r} {w} (revealed by face-up indicator card {r} from the undealt stub). Any trump beats non-trump cards.|Triunfo: {1} {2:l} (por la carta destapada, {3}). Cualquier triunfo gana a las cartas de otros palos.
Trump suit: {r} {w}. Any trump beats cards of the led suit.|Triunfo: {1} {2:l}. Cualquier triunfo gana a las cartas del palo de salida.
Mandatory Overtrump: If void in the led suit, you must play {r} trump — and if a trump is already on the table, you must beat it if you can.|Hay que subir: si no tienes del palo de salida, debes jugar triunfo {1}; y si ya hay uno en la mesa, ganarle si puedes.
Mandatory Trump: If void in the led suit and you hold {r} trump, you must play a trump.|Triunfo obligatorio: si no tienes del palo de salida y tienes triunfo {1}, debes jugarlo.
Locked suit: {r} {w} cannot be led until a {r} card has been played on an earlier trick (unless you only hold {r}).|Palo cerrado: nadie sale con {1} {2:l} hasta que se haya jugado un {3} en otra ronda (salvo que solo te quede {4}).
Tricks: {n} penalty pt(s) per trick won.|Rondas: {1} {1|punto|puntos} de castigo por cada una.
Tricks: {n} pt(s) per trick won.|Rondas: {1} por cada una que ganes.
Penalty cards: {r}.|Cartas de castigo: {1:s}.
Card points: {r}.|Cartas con puntos: {1:s}.
All {r}: {n} pt(s)|Cada {1}: {2}
All {r}: {n}|Cada {1}: {2}
{r}: {n} pt(s)|{1}: {2}
All {n}s|Todos los {1}
All Aces|Todos los ases
All Kings|Todos los reyes
All Queens|Todas las reinas
All Jacks|Todas las jotas
{w} (Us)|{1} (nosotros)
{w} (Them)|{1} (ellos)
Shoot the Moon: Take all {n} penalty pts → you score 0 and every opponent takes +{n}.|Disparar a la luna: llévate los {1} puntos de castigo → tú sumas 0 y cada rival, +{2}.
Shoot the Moon: Win all {n} tricks → you score 0 and every opponent takes +{n}.|Disparar a la luna: gana las {1} rondas → tú sumas 0 y cada rival, +{2}.
Shoot the Moon: Capture every penalty card in the hand to score 0 penalties yourself while every opponent suffers −{n}.|Disparar a la luna: llévate todas las cartas de castigo → tú no pagas nada y cada rival pierde {1}.
Exact Contract: If your team hits its combined bid (b tricks), score +{n} + {n}×b (e.g., bid {n} & win {n} → +{n} pts). Miss by k tricks (over OR under) → −{n}×k pts.|Apuesta exacta: si tu equipo acierta su apuesta, +{1} y +{2} por ronda apostada (ej.: apostar {3} y ganar {4} → +{5}). Si falla, por más O por menos → −{6} por ronda de diferencia.
Exact Contract: If you win your exact bid (b tricks), score +{n} + {n}×b (e.g., bid {n} & win {n} → +{n} pts). Miss by k tricks (over OR under) → −{n}×k pts.|Apuesta exacta: si aciertas tu apuesta, +{1} y +{2} por ronda apostada (ej.: apostar {3} y ganar {4} → +{5}). Si fallas, por más O por menos → −{6} por ronda de diferencia.
Minimum Contract: Combined team tricks ≥ combined team bid → +{n}×bid pts.|Apuesta mínima: si tu equipo llega a su apuesta → +{1} por ronda apostada.
Minimum Contract: Tricks won ≥ bid → +{n}×bid pts.|Apuesta mínima: si llegas a tu apuesta → +{1} por ronda apostada.
Minimum Contract: Combined team tricks ≥ combined team bid → +{n}×bid pts + {n}.|Apuesta mínima: si tu equipo llega a su apuesta → +{1} por ronda apostada, y {2} más.
Minimum Contract: Tricks won ≥ bid → +{n}×bid pts + {n}.|Apuesta mínima: si llegas a tu apuesta → +{1} por ronda apostada, y {2} más.
Overtricks (bags) cost −{n} pt each.|Cada ronda de más cuesta {1}.
Fall short (set) → −{n}×bid pts.|Si no llegas → −{1} por ronda apostada.
Individual NIL (bid 0): win 0 tricks → +{n} pts; win ≥1 trick → −{n} pts.|Apostar cero: si no ganas ninguna ronda → +{1}; si ganas alguna → −{2}.
Set Bonus (★): Capture at least {n} of [{x}] → {x}.|Premio por grupo (★): llévate al menos {1} de [{2}] → {3}.
Set Penalty (★): Capture at least {n} of [{x}] → {x}.|Castigo por grupo (★): si te llevas al menos {1} de [{2}] → {3}.
Trick Parity: Finish with an even number of tricks → {x}.|Rondas pares: termina con un número par de rondas → {1}.
Trick Parity: Finish with an odd number of tricks → {x}.|Rondas impares: termina con un número impar de rondas → {1}.
Last Trick: Winning the final trick (Trick {n}) → {x}.|Última ronda: ganar la ronda {1} → {2}.
{n} starred ★ cards|{1} cartas con ★
{n} target cards|{1} cartas
multiplies your total hand score by {n}×|multiplica por {1} tus puntos de la mano
multiplies your hand score by {n}×|multiplica por {1} tus puntos de la mano
awards {n} pts|{1} puntos
costs {n} pts|{1} puntos
{n} pt each (avoid)|{1} por ronda (evítalas)
{n} pt each|{1} por ronda
{n}× total score|{1}× puntos
{n}× score|{1}× puntos
{n} pt(s)|{1} {1|punto|puntos}
Set Bonus: capture ≥{n} of [{x}] → {x}|Grupo: llévate {1} o más de [{2}] → {3}
Set Penalty: capture ≥{n} of [{x}] → {x}|Grupo: si te llevas {1} o más de [{2}] → {3}
Even Tricks {w}: finish with even trick count → {x}|Termina con rondas pares → {2}
Odd Tricks {w}: finish with odd trick count → {x}|Termina con rondas impares → {2}
Last Trick: win final trick → {x}|Gana la última ronda → {1}
Exact bid → +{n} + {n}/bid|Acertar → +{1} y +{2} por ronda apostada
Miss → −{n}/off|Fallar → −{1} por ronda de diferencia
Make ≥bid → +{n}/bid|Llegar → +{1} por ronda apostada
Set −{n}/bid|No llegar: −{1} por ronda apostada
Bag −{n}|De más: −{1}
NIL ±{n}|Cero: ±{1}
Take all {n} → you 0, others +{n}|Llévate los {1} → tú 0, los demás +{2}
Take all penalties → you 0, others −{n}|Llévate todos los castigos → tú 0, los demás −{1}
{r} leads Trick 1|El {1} abre la primera ronda
Dealer can't make bids sum to {n}|El repartidor no puede hacer que las apuestas sumen {1}
Break {r} first|Primero hay que abrir {1}
Must lead {r} on Trick 1|Debes salir con el {1}
{r} {w} cannot be led until broken|No se puede salir con {1} {2:l} hasta que se abra
Follow suit ({r} {w})|Sigue el palo ({1} {2:l})
Void in {r} — must overtrump in {r}|No tienes {1}: sube con triunfo {2}
Void in {r} — must trump with {r}|No tienes {1}: juega triunfo {2}
Trick won by {w}|Ronda para {1}
Trick won by|Ronda para
Final trick won by|Última ronda para
`;

  const table = (text) => new Map(text.split("\n").filter((l) => l.includes("|")).map((l) => { const k = l.indexOf("|"); return [l.slice(0, k), l.slice(k + 1)]; }));
  const lines = table(LINES), pieces = table(PIECES);
  const HOLE = { n: "([−+±-]?\\d[\\d.,]*)", w: "([^.:!?|]{1,60}?)", x: "(.+?)", r: "(.+?)", p: "(1st|2nd|3rd|4th|last)" };
  const patterns = [...table(PATTERNS)].map(([en, es]) => {
    const kinds = [];
    const source = en.replace(/\{([nwxrp])\}|\(s\)|[.*+?^${}()|[\]\\]/g, (m, k) => (k ? (kinds.push(k), HOLE[k]) : m === "(s)" ? "s?" : `\\${m}`));
    return { re: new RegExp(`^${source}$`), kinds, es };
  });

  const low = (s) => (/^[A-ZÁÉÍÓÚÑ][a-záéíóúñ]/.test(s) ? s[0].toLowerCase() + s.slice(1) : s);
  const cap = (s) => s.replace(/\p{L}/u, (c) => c.toUpperCase());
  const flip = (s) => (/^[a-z]/.test(s) ? s[0].toUpperCase() + s.slice(1) : /^[A-Z]/.test(s) ? s[0].toLowerCase() + s.slice(1) : null);
  const wordless = (s) => !/^\d+s$/.test(s) && !/NIL|[a-z]{2}|\b[A-Z][a-z]|\b(?:in|of|or|to)\b/.test(s);

  const BOTS = { "L0": "Nivel 0: juega al azar", "L1a": "Nivel 1: novato", "L1b": "Nivel 1+: despierto", "L2": "Nivel 2: calculador", "L2+": "Nivel 2+: calculador", "L3": "Nivel 3: estratega", "L3-GM Boss": "Nivel 3: gran maestro",
    "L4": "Nivel 4: intuitivo", "L5 v2c": "Nivel 5: puro instinto (clásico)", "L6 v2c": "Nivel 6: rápido (clásico)", "L6+ v2c": "Nivel 6+: fuerte (clásico)", "L6 Boss v2c": "Nivel 6: jefe (clásico)",
    "L5 v3": "Nivel 5: puro instinto", "L6 v3": "Nivel 6: rápido", "L6+ v3": "Nivel 6+: fuerte", "L6 Boss v3": "Nivel 6: el jefe" };

  const RANK = { Ace: "As", King: "Rey", Queen: "Reina", Jack: "Jota" };
  const cardName = (rank, suit) => `${RANK[rank] || rank} de ${lines.get(suit).toLowerCase()}`;

  /* ---- one line into Spanish, or null if there is no saying it ---- */
  function special(s) {
    let m;
    if ((m = s.match(/^Whoever holds the (\w+) of (\w+)$/))) return `Quien tenga ${/^[QJ]/.test(m[1]) ? "la" : "el"} ${low(cardName(m[1], m[2]))}`;
    if (/^(?:All .|(?:10|[2-9JQKA])[♣♦♠♥]): .* · /.test(s)) return s.split(" · ").map(put).join(" · ");
    // how the hand went: "Ouch. You and West took 13."
    if ((m = s.match(/^(Not a scratch! |Ouch\. )?(.{1,60}) took (\d+)\.$/))) {
      const who = put(m[2]), many = / and /.test(m[2]), n = `${m[3]} ${m[3] === "1" ? "punto" : "puntos"}`;
      const text = who === "Tú" ? `Te comiste ${n}.` : `${many ? who.replace(/^Tú y (.+)$/, "$1 y tú") : who} se ${many ? "comieron" : "comió"} ${n}${many ? " cada uno" : ""}.`;
      return (m[1] ? (m[1][0] === "N" ? "¡Ni un rasguño! " : "¡Ay! ") : "") + text;
    }
    if (/ played .*\. .* played /.test(s)) return s.split(". ").map(put).join(". ");
    if ((m = s.match(/^(L\d[^:]*):/))) return BOTS[m[1]] || null;
    if ((m = s.match(/^(.{1,30}) \((L\d.*)\)$/))) return `${put(m[1])} (${special(m[2]) || m[2]})`;
    // "Queen of Spades, worth 13 (newly received) (not playable now)"
    if ((m = s.match(/^(\w+) of (Clubs|Diamonds|Spades|Hearts)(?:, worth ([^(]+?))?( \(newly received\))?( \(not playable now\))?$/))) {
      return cardName(m[1], m[2]) + (m[3] ? `, vale ${m[3] === "part of a set" ? "para un grupo" : m[3]}` : "") + (m[4] ? " (recién recibida)" : "") + (m[5] ? " (ahora no se puede jugar)" : "");
    }
    // several endings in one breath
    if (/(?:, | or | and )(?:when|after) /.test(s) && /^(?:when|after) /.test(s)) {
      return s.split(/(, | or | and )(?=(?:when|after) )/).map((p, i) => (i % 2 ? { ", ": ", ", " or ": " o ", " and ": " y " }[p] : put(p))).join("");
    }
    // "West: 2 of 3 hands"
    if ((m = s.match(/^(?:([^:]{1,40}): )?([−\d.]+)(, needs | of )(\d+)( ahead| below zero| hands| tricks| bids| moons)?$/))) {
      const what = { " ahead": " de ventaja", " below zero": " bajo cero", " hands": " manos", " tricks": " rondas", " bids": " apuestas", " moons": " lunas" }[m[5]] || "";
      return `${m[1] ? `${m[1] === "Tied" ? "Empate" : put(m[1])}: ` : ""}${m[2]}${m[3] === " of " ? " de " : ", de "}${m[4]}${what}`;
    }
    return null;
  }

  const PLACE = { "1st": "1.er", "2nd": "2.º", "3rd": "3.er", "4th": "4.º", last: "último" };
  function pattern(s) {
    for (const p of patterns) {
      const m = s.match(p.re);
      if (!m) continue;
      return p.es.replace(/\{(\d)(?::(\w)|\|([^|}]*)\|([^}]*))?\}/g, (_, i, how, one, many) => {
        const raw = m[i], kind = p.kinds[i - 1];
        if (one !== undefined) return raw.replace(/^\+/, "") === "1" ? one : many;
        const said = kind === "p" ? PLACE[raw] : kind === "n" ? raw : kind === "r" && how !== "s" ? raw : put(raw);
        return how === "l" ? low(said) : said;
      });
    }
    return null;
  }

  function whole(s) {
    let hit = lines.get(s) ?? special(s);
    if (hit == null) { hit = pattern(s); if (hit && /^[A-Z]/.test(s) && /^\p{Ll}/u.test(hit)) hit = cap(hit); }
    if (hit != null) return hit.replace(/ (y|e|o) Tú\b/g, " $1 tú");
    const other = flip(s);
    if (!other) return null;
    const alt = lines.get(other) ?? pattern(other);
    return alt == null ? null : /^[a-z]/.test(s) ? low(alt) : cap(alt);
  }

  const JOINTS = [[/(?<=[.!?]) /, " "], [" · ", " · "], [", ", ", "], [" and ", " y "], [" & ", " y "], [" or ", " o "]];
  const known = new Map();
  function find(s) {
    if (known.has(s)) return known.get(s);
    let out = wordless(s) && !lines.has(s) ? s : whole(s);
    if (out == null) {      // take it apart at its joints; every part has to be known
      for (const [at, glue] of JOINTS) {
        const parts = s.split(at);
        if (parts.length < 2) continue;
        const said = parts.map(find);
        if (said.every((p) => p != null)) { out = said.join(glue); break; }
      }
    }
    if (out == null) {      // or without its full stop
      const m = s.match(/^(.+?)([.:,;!?…]+)$/su), head = m && find(m[1]);
      if (head != null) out = head + m[2];
    }
    if (out == null) {      // or leave out the punctuation round it
      const m = s.match(/^([^\p{L}]*)(.*?)([^\p{L}]*)$/su);
      if (m && (m[1] || m[3]) && m[2]) { const mid = find(m[2]); if (mid != null) out = m[1] + mid + m[3]; }
    }
    if (known.size > 4000) known.clear();
    known.set(s, out);
    return out;
  }

  const missed = new Set(), said = new Set();
  function put(s) {
    const hit = find(s);
    if (hit == null) missed.add(s);
    return hit ?? s;
  }
  // Spaces and line breaks round the text are kept; those inside it are evened out.
  function t(text, small = null) {
    if (now === "en" || text == null) return text;
    const m = String(text).match(/^(\s*)([\s\S]*?)(\s*)$/), key = m[2].replace(/\s+/g, " ");
    if (!key || said.has(key)) return text;
    const out = small?.get(key) ?? put(key);
    if (out !== key) { if (said.size > 6000) said.clear(); said.add(out); }
    return m[1] + out + m[3];
  }
  const deep = (v) => (typeof v === "string" ? t(v) : Array.isArray(v) ? v.map(deep) : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, deep(x)])) : v);

  /* ---- the page: text and labels, as they arrive ---- */
  const ATTRS = ["title", "aria-label", "placeholder", "label"], WHERE = ATTRS.map((a) => `[${a}]`).join();
  const was = new WeakMap();        // a text node, or an element: what it said in English, and what we made of it
  const pocket = (el) => (el?.closest?.(".clause-params, .clause-list") ? pieces : null);
  function text(node) {
    const el = node.parentElement, rec = was.get(node);
    if (!el || /^(SCRIPT|STYLE|TEXTAREA)$/.test(el.tagName) || el.closest('[translate="no"]')) return;
    if (rec && rec.out === node.data) return;
    if (!/\p{L}/u.test(node.data)) return;
    const en = node.data, out = t(en, pocket(el));
    if (out === en) { was.delete(node); return; }
    was.set(node, { en, out });
    node.data = out;
  }
  function labels(el) {
    let rec = was.get(el);
    if (el.closest('[translate="no"]')) return;
    for (const a of ATTRS) {
      const v = el.getAttribute(a);
      if (!v || rec?.[a]?.out === v) continue;
      const out = t(v, pocket(el));
      if (out === v) continue;
      if (!rec) was.set(el, (rec = {}));
      rec[a] = { en: v, out };
      el.setAttribute(a, out);
    }
  }
  function walk(root) {
    if (root.nodeType === 3) return text(root);
    if (root.nodeType !== 1) return undefined;
    if (root.matches(WHERE)) labels(root);
    for (const el of root.querySelectorAll(WHERE)) labels(el);
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    while (w.nextNode()) text(w.currentNode);
    return undefined;
  }
  function restore(root) {
    const back = (n) => { const r = was.get(n); if (r && r.out === n.data) n.data = r.en; };
    for (const el of root.querySelectorAll(WHERE)) { const r = was.get(el); for (const a of ATTRS) if (r?.[a] && el.getAttribute(a) === r[a].out) el.setAttribute(a, r[a].en); was.delete(el); }
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    while (w.nextNode()) { back(w.currentNode); was.delete(w.currentNode); }
  }
  // What an element said before it was put into another language
  const source = (el) => [...el.childNodes].map((n) => (n.nodeType === 3 ? (was.get(n)?.out === n.data ? was.get(n).en : n.data) : source(n))).join("");

  const eye = new MutationObserver((list) => {
    for (const m of list) {
      if (m.type === "childList") for (const n of m.addedNodes) { if (n.isConnected) walk(n); }
      else if (m.type === "characterData") text(m.target);
      else labels(m.target);
    }
    eye.takeRecords();      // our own changes
  });
  const root = document.documentElement;
  function start() {
    root.lang = now;
    if (now === "en") return;
    walk(root);
    eye.observe(root, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRS });
  }

  const listeners = [];
  function set(l) {
    if (l === now || !LANGS[l]) return;
    eye.disconnect();
    if (now !== "en") restore(root);
    now = l;
    keep(l);
    const url = new URL(location.href);
    if (url.searchParams.has("lang")) { url.searchParams.delete("lang"); history.replaceState(history.state, "", url); }
    said.clear();
    root.lang = l;
    for (const fn of listeners) fn(l);
    start();
  }

  // One button in the header, saying the language it brings
  function offer(change) {
    if (change) listeners.push(change);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "lang-btn";
    btn.className = "ctrl-btn";
    btn.translate = false;
    const label = () => {
      const to = now === "en" ? "es" : "en";
      btn.lang = to;
      btn.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.800"><circle cx="12" cy="12" r="8.500"/><path d="M3.500 12h17M12 3.500c5 5 5 12 0 17c-5-5-5-12 0-17Z"/></svg><span class="wide">${LANGS[to]}</span><span class="short">${to.toUpperCase()}</span>`;
      btn.setAttribute("aria-label", LANGS[to]);
      btn.title = LANGS[to];
    };
    label();
    listeners.push(label);
    btn.addEventListener("click", () => set(now === "en" ? "es" : "en"));
    (document.getElementById("theme-btn") || document.getElementById("speed-toggle")).after(btn);
  }

  start();
  window.Lang = { t, deep, source, set, offer, missed, get now() { return now; } };
})();
