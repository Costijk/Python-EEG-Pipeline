import json
import importlib

QUEUE_NAME = "eeg_files"

def main() -> None:
    try:
        pika = importlib.import_module("pika")
    except ModuleNotFoundError as exc:
        if exc.name == "pika":
            raise RuntimeError("Install the RabbitMQ client with `python -m pip install pika`.") from exc
        raise

    connection = pika.BlockingConnection(pika.ConnectionParameters("localhost"))
    # Opens a TCP connection to the RabbitMQ server running on this machine
    channel = connection.channel()
    # A channel is the lightweight "line" inside the connection where we send commands

    channel.queue_declare(queue=QUEUE_NAME, durable=True)
    # durable=True: the queue itself survives a RabbitMQ restart
    # Declaring is idempotent: if the queue already exists with the same settings, nothing happens

    for subject in range(11, 16):
        for run in (1, 2):
            message = {"subject": subject, "run": run}
            # Only a reference to the file, not the signal: messages stay tiny

            channel.basic_publish(
                exchange="",
                routing_key=QUEUE_NAME,
                body=json.dumps(message),
                properties=pika.BasicProperties(delivery_mode=2),
            )
            # exchange="" is the default exchange, which delivers to the queue named in routing_key
            # delivery_mode=2 marks the message as persistent: it is written to disk
            # json.dumps turns the dict into a string, because the message body is just bytes

            print(f"Sent {message}")

    connection.close()


if __name__ == "__main__":
    main()