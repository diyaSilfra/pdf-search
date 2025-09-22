import pdfplumber
import pandas as pd
from typing import Literal

def extract_pdf_content_with_tables(
    pdf_path: str, 
    output_format: Literal['markdown', 'html'] = 'markdown'
) -> str:
    """
    Extracts all text and tables from a PDF, preserving the reading order.

    This function iterates through each page of the PDF, identifies the
    vertical positions of both text lines and tables, and sorts them to
    reconstruct the original document flow.

    Args:
        pdf_path (str): The file path to the PDF document.
        output_format (Literal['markdown', 'html']): The desired format for tables.
                                                     Defaults to 'markdown'.

    Returns:
        str: A single string containing all extracted text and formatted tables
             in the correct order.
             
    Raises:
        FileNotFoundError: If the pdf_path does not exist.
        ValueError: If an unsupported output_format is provided.
    """
    # Validate output format
    if output_format not in ['markdown', 'html']:
        raise ValueError("output_format must be either 'markdown' or 'html'")

    full_content = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            page_elements = []

            # --- 1. Find all tables and their bounding boxes ---
            tables = page.find_tables()
            table_bboxes = [tbl.bbox for tbl in tables]
            
            # Helper function to check if a point is within any table bbox
            def is_within_any_table(y_coord, bboxes):
                return any(bbox[1] <= y_coord <= bbox[3] for bbox in bboxes)

            # --- 2. Extract and format table data ---
            for i, table in enumerate(tables):
                # Extract data, handling potential None values
                raw_data = table.extract()
                if not raw_data:
                    continue
                
                # Use first row as header, or generate generic headers
                header = raw_data[0]
                body = raw_data[1:]
                
                # Clean header: replace None/empty strings with a placeholder
                if not all(header):
                    header = [f"Col_{j+1}" for j in range(len(header))]

                df = pd.DataFrame(body, columns=header)
                
                # Format table based on the specified output format
                if output_format == 'markdown':
                    formatted_table = df.to_markdown(index=False)
                else: # 'html'
                    formatted_table = df.to_html(index=False, border=1)

                # Add the formatted table to our list of page elements
                # The 'top' position is the y-coordinate of the top of the table's bounding box
                page_elements.append({
                    'top': table.bbox[1], 
                    'type': 'table', 
                    'content': formatted_table
                })

            # --- 3. Extract text lines that are NOT part of any table ---
            # extract_text_lines() is better than extract_text() for preserving order
            text_lines = page.extract_text_lines(return_chars=False)
            for line in text_lines:
                # Check if the vertical center of the line is inside a table
                line_midpoint = (line['top'] + line['bottom']) / 2
                if not is_within_any_table(line_midpoint, table_bboxes):
                    page_elements.append({
                        'top': line['top'],
                        'type': 'text',
                        'content': line['text']
                    })

            # --- 4. Sort all elements by their 'top' position ---
            sorted_elements = sorted(page_elements, key=lambda x: x['top'])
            
            # --- 5. Join the content of sorted elements ---
            page_content = "\n\n".join([el['content'] for el in sorted_elements if el['content']])
            full_content.append(page_content)
            
    return "\n\n--- Page Break ---\n\n".join(full_content)


# --- Example Usage ---
if __name__ == '__main__':
    # NOTE: You need to create or download a sample PDF file and place it
    # in the same directory as this script, or provide the full path.
    # For this example, let's assume a file named 'sample_report.pdf' exists.
    
    pdf_file_path = './project_files/Aggregating_Supplemental_Wages_with_Prior_Earnings.pdf'
    
    try:
        # Extract content with tables formatted as Markdown
        print("--- EXTRACTING WITH MARKDOWN TABLES ---")
        markdown_output = extract_pdf_content_with_tables(pdf_file_path, output_format='markdown')
        print(markdown_output)
        
        # Optionally, save the result to a file
        with open('output_markdown.md', 'w', encoding='utf-8') as f:
            f.write(markdown_output)
        print("\n[SUCCESS] Markdown output saved to 'output_markdown.md'")

        print("\n" + "="*50 + "\n")

        # Extract content with tables formatted as HTML
        print("--- EXTRACTING WITH HTML TABLES ---")
        html_output = extract_pdf_content_with_tables(pdf_file_path, output_format='html')
        print(html_output)

        # Optionally, save the result to a file
        with open('output_html.html', 'w', encoding='utf-8') as f:
            f.write(html_output)
        print("\n[SUCCESS] HTML output saved to 'output_html.html'")

    except FileNotFoundError:
        print(f"[ERROR] The file '{pdf_file_path}' was not found.")
        print("Please ensure the PDF file exists and the path is correct.")
    except Exception as e:
        print(f"[ERROR] An unexpected error occurred: {e}")