"""Локальный обработчик для настольного интерфейса. По одному JSON на строку."""
import json
import sys
from pathlib import Path


def send(data):
    line = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    sys.stdout.buffer.write(line.encode('utf-8') + b'\n')
    sys.stdout.buffer.flush()


def main():
    try:
        from PIL import Image
        from pipeline import MAX_BYTES, Pipeline, as_uri, decode
        pipe = Pipeline()
    except Exception:
        send({'error': 'Не удалось запустить распознавание. Проверьте папки runtime и models.'})
        return 1

    send({'ready': True})
    for line in sys.stdin.buffer:
        try:
            request = json.loads(line.decode('utf-8-sig'))
            path = Path(request['path'])
            engine = request.get('engine', 'easyocr')
            if not path.is_absolute():
                raise ValueError
        except (ValueError, KeyError, TypeError):
            send({'error': 'Укажите полный путь к фотографии.'})
            continue

        try:
            with path.open('rb') as source:
                data = source.read(MAX_BYTES + 1)
            frame = decode(data)
            pipe.select(engine)
            result = pipe.analyze(frame, pictures=True)
            result['original'] = as_uri(frame)
            send(result)
        except FileNotFoundError:
            send({'error': 'Файл не найден. Выберите фотографию ещё раз.'})
        except PermissionError:
            send({'error': 'Нет доступа к файлу. Проверьте права на чтение.'})
        except (OSError, ValueError, Image.DecompressionBombError):
            send({'error': 'Нужен корректный JPG или PNG до 25 МБ и 26 Мп со сторонами от 16 пикселей.'})
        except Exception:
            send({'error': 'Не удалось обработать изображение. Попробуйте другую фотографию.'})
    return 0


if __name__ == '__main__':
    sys.exit(main())
