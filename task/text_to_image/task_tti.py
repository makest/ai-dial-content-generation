import asyncio
from datetime import datetime

from task._models.custom_content import Attachment
from task._utils.constants import API_KEY, DIAL_URL, DIAL_CHAT_COMPLETIONS_ENDPOINT
from task._utils.bucket_client import DialBucketClient
from task._utils.model_client import DialModelClient
from task._models.message import Message
from task._models.role import Role

class Size:
    """
    The size of the generated image.
    """
    square: str = '1024x1024'
    height_rectangle: str = '1024x1792'
    width_rectangle: str = '1792x1024'


class Style:
    """
    The style of the generated image. Must be one of vivid or natural.
     - Vivid causes the model to lean towards generating hyper-real and dramatic images.
     - Natural causes the model to produce more natural, less hyper-real looking images.
    """
    natural: str = "natural"
    vivid: str = "vivid"


class Quality:
    """
    The quality of the image that will be generated.
     - ‘hd’ creates images with finer details and greater consistency across the image.
    """
    standard: str = "standard"
    hd: str = "hd"

async def _save_images(attachments: list[Attachment]):
    # Create DIAL bucket client
    async with DialBucketClient(api_key=API_KEY, base_url=DIAL_URL) as bucket_client:
        # Iterate through Images from attachments
        for idx, attachment in enumerate(attachments):
            if attachment.url:
                # Download the image
                image_data = await bucket_client.get_file(attachment.url)
                
                # Save locally
                filename = f"generated_image_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{idx}.png"
                with open(filename, 'wb') as f:
                    f.write(image_data)
                
                # Print confirmation
                print(f"Image saved locally as: {filename}")


def start() -> None:
    # Create DialModelClient
    client = DialModelClient(
        endpoint=DIAL_CHAT_COMPLETIONS_ENDPOINT,
        deployment_name="dall-e-3",
        api_key=API_KEY
    )
    
    # Generate image for "Sunny day on Bali"
    prompt = "Sunny day on Bali"
    messages = [Message(role=Role.USER, content=prompt)]
    
    # Configure the picture for output via custom_fields
    custom_fields = {
        "size": Size.square,
        "style": Style.vivid,
        "quality": Quality.hd
    }
    
    print(f"Generating image for prompt: '{prompt}'")
    response = client.get_completion(messages=messages, custom_fields=custom_fields)
    
    # Get attachments from response and save generated images
    if response.custom_content and response.custom_content.attachments:
        print(f"\nReceived {len(response.custom_content.attachments)} attachment(s)")
        asyncio.run(_save_images(response.custom_content.attachments))
        print("\nAll images saved successfully!")
    else:
        print("No attachments found in response")
    
    # Test with Google image generation model (imagegeneration@005)
    print("\n" + "="*50)
    print("Testing with Google image generation model...")
    print("="*50 + "\n")
    
    google_client = DialModelClient(
        endpoint=DIAL_CHAT_COMPLETIONS_ENDPOINT,
        deployment_name="imagegeneration@005",
        api_key=API_KEY
    )
    
    # Google model doesn't support the same custom_fields as DALL-E-3
    google_response = google_client.get_completion(messages=messages)
    
    if google_response.custom_content and google_response.custom_content.attachments:
        print(f"\nReceived {len(google_response.custom_content.attachments)} attachment(s) from Google")
        asyncio.run(_save_images(google_response.custom_content.attachments))
        print("\nAll Google images saved successfully!")
    else:
        print("No attachments found in Google response")


start()
