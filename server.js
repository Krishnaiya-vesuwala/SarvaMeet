const express = require('express');
const http = require('http');
const WebSocket = require('ws');
const axios = require('axios');
const bodyParser = require('body-parser');

const app = express();
const server = http.createServer(app);
const wss = new WebSocket.Server({ server });
const port = 3000;

app.use(bodyParser.raw({ limit: '10mb' }));

// WebSocket connection handling
wss.on('connection', (ws) => { 
    console.log('Client connected');

    // When a message is received from the client
    ws.on('message', async (message) => {
        console.log('Received message:', message);
        try {
            // Forward the received Blob to the /process-image route in Flask
            const response = await axios.post('http://localhost:5000/process-image', message, {
                headers: {
                    'Content-Type': 'application/octet-stream' // Set appropriate content type
                }
            });
            
            // Log the response from Flask server
           

            // Get the gesture from the response
            const textResponse = response.data.textResponse;
            console.log('Response from Flask:', textResponse);

            // Send the entire text response as is
            ws.send(JSON.stringify({ textResponse }));
        } catch (error) {
            console.error('Error processing image:', error.message);
            ws.send(JSON.stringify({ error: 'Failed to process image' }));
        }
    });
});

// Start the HTTP server
server.listen(port, 'localhost', () => {
    console.log(`Server listening at http://localhost:${port}`);
});
