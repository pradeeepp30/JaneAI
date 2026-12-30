const net = require('node:net');
// One fixed destination. Never parse client input as an upstream address.
const server = net.createServer(client => {
  const web = net.connect(3000, 'frontend');
  const close = () => { client.destroy(); web.destroy(); };
  for (const socket of [client, web]) {
    socket.once('error', close);
    socket.once('close', close);
    socket.setTimeout(630000, close);
  }
  client.pipe(web).pipe(client);
});
server.maxConnections = 128;
server.listen(3000, '0.0.0.0');
